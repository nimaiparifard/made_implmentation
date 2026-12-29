"""
Noisy-edge detectors. Every detector returns a noise score per undirected edge
([E] tensor, higher = more likely noisy) for the columns of `und` ([2, E], u < v).

Prompt-free by design: no LLM is queried to judge edges. The only LLM involvement is the
frozen/fine-tuned node embedding that is also the GNN input.

Previous methods implemented as baselines
  random          DropEdge-style control (random removal)
  jaccard         GCN-Jaccard (Wu et al., IJCAI 2019): Jaccard similarity of raw features
  svd             GCN-SVD (Entezari et al., WSDM 2020): low-rank adjacency reconstruction
  cosine          GNNGuard-style (Zhang & Zitnik, NeurIPS 2020) cosine pruning on the
                  node embeddings (this is also the "cosine" half of our method)
  linkpred        single in-sample link predictor (RS-GNN / PTDNet / NeuralSparse family)
  uncert_std      K-model edge-predictor disagreement (the previous structure_enahncer idea)

Ours
  structure       out-of-fold link prediction: an edge is suspicious if a GNN that never saw
                  it (and did not message-pass over it) finds it implausible
  hybrid(alpha)   alpha * rank(structure) + (1 - alpha) * rank(cosine)
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse.linalg import svds
from scipy.stats import rankdata
from torch_geometric.utils import negative_sampling

from common import GNNEncoder
from structure_refinement.denoise_utils import full_edge_index


# ----------------------------------------------------------------------------- baselines
def random_scores(num_edges: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.rand(num_edges, generator=g)


def jaccard_scores(und: torch.Tensor, x: torch.Tensor, chunk: int = 4096) -> torch.Tensor:
    """noise = 1 - Jaccard(binarised raw features of u, v)."""
    xb = (x.cpu() > 0).float()
    out = []
    for s in range(0, und.shape[1], chunk):
        u, v = und[0, s:s + chunk], und[1, s:s + chunk]
        inter = (xb[u] * xb[v]).sum(1)
        union = xb[u].sum(1) + xb[v].sum(1) - inter
        out.append(1.0 - inter / union.clamp(min=1.0))
    return torch.cat(out)


def svd_scores(und: torch.Tensor, num_nodes: int, rank: int = 15) -> torch.Tensor:
    """noise = -(rank-k reconstruction of the adjacency at the edge); weak entries are noisy."""
    row = torch.cat([und[0], und[1]]).numpy()
    col = torch.cat([und[1], und[0]]).numpy()
    a = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(num_nodes, num_nodes))
    u, s, vt = svds(a, k=rank)
    ui, vj = u[und[0].numpy()], vt.T[und[1].numpy()]
    recon = (ui * s * vj).sum(1)
    return torch.from_numpy(-recon).float()


def cosine_scores(und: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
    """noise = 1 - cosine(emb[u], emb[v])."""
    z = F.normalize(emb.float().cpu(), dim=1)
    return 1.0 - (z[und[0]] * z[und[1]]).sum(1)


# ------------------------------------------------------------------- link-prediction family
class _LinkModel(nn.Module):
    def __init__(self, in_dim, hidden, dropout):
        super().__init__()
        self.enc = GNNEncoder(in_dim, hidden, hidden, n_layers=2, gnn_type='SAGE',
                              dropout=dropout, batch_norm=0)
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def encode(self, x, ei):
        return self.enc(x, ei)

    def score(self, z, pairs):
        return self.dec(z[pairs[0]] * z[pairs[1]]).squeeze(-1)


def _fit_and_score(x, und_train, und_eval, num_nodes, full_ei, hidden, epochs, lr, dropout, wd, device):
    """Train on `und_train` (message passing + positives), return sigmoid scores of `und_eval`."""
    model = _LinkModel(x.shape[1], hidden, dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    mp_ei = full_edge_index(und_train).to(device)
    pos = und_train.to(device)
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        z = model.encode(x, mp_ei)
        # negatives avoid every observed edge (also the held-out ones)
        neg = negative_sampling(full_ei, num_nodes=num_nodes, num_neg_samples=pos.shape[1])
        logits = torch.cat([model.score(z, pos), model.score(z, neg)])
        labels = torch.cat([torch.ones(pos.shape[1]), torch.zeros(neg.shape[1])]).to(device)
        F.binary_cross_entropy_with_logits(logits, labels).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        z = model.encode(x, mp_ei)
        return torch.sigmoid(model.score(z, und_eval.to(device))).cpu()


def link_prediction_scores(und: torch.Tensor, emb: torch.Tensor, num_nodes: int,
                           folds: int = 5, repeats: int = 3, hidden: int = 256, epochs: int = 300,
                           lr: float = 0.001, dropout: float = 0.0, wd: float = 5e-4,
                           seed: int = 0, device: str = 'cuda') -> dict:
    """
    Out-of-fold edge plausibility. Edges are split into `folds`; for each fold a fresh GNN
    link predictor is trained (and message-passes) on the other folds only, then scores the
    held-out edges. Repeated `repeats` times with new fold assignments.

    folds=1 degenerates to the classic in-sample predictor (trains and scores all edges).

    Returns dict(mean=[E], std=[E]) over repeats of the plausibility probability.
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    x = emb.float().to(device)
    full_ei = full_edge_index(und).to(device)
    n_edges = und.shape[1]
    probs = torch.zeros(repeats, n_edges)
    for r in range(repeats):
        g = torch.Generator().manual_seed(seed * 1000 + r)
        torch.manual_seed(seed * 1000 + r)
        if folds <= 1:
            probs[r] = _fit_and_score(x, und, und, num_nodes, full_ei, hidden, epochs, lr,
                                      dropout, wd, device)
            continue
        fold_id = torch.randperm(n_edges, generator=g) % folds
        for k in range(folds):
            held = fold_id == k
            probs[r, held] = _fit_and_score(x, und[:, ~held], und[:, held], num_nodes, full_ei,
                                            hidden, epochs, lr, dropout, wd, device)
    return {'mean': probs.mean(0), 'std': probs.std(0) if repeats > 1 else torch.zeros(n_edges)}


# ------------------------------------------------------------------------------- combination
def rank_normalise(score: torch.Tensor) -> torch.Tensor:
    """Percentile rank in (0, 1]; makes scores of different scale/units combinable."""
    r = rankdata(score.cpu().numpy(), method='average')
    return torch.from_numpy(r / len(r)).float()


def combine(structure_noise: torch.Tensor, cosine_noise: torch.Tensor, alpha: float) -> torch.Tensor:
    """noise = alpha * structure + (1 - alpha) * cosine, both rank-normalised."""
    return alpha * rank_normalise(structure_noise) + (1.0 - alpha) * rank_normalise(cosine_noise)


def top_percent_mask(noise: torch.Tensor, percent: float) -> torch.Tensor:
    """bool mask of the `percent`% highest-noise edges (those to remove)."""
    k = int(round(noise.numel() * percent / 100.0))
    mask = torch.zeros(noise.numel(), dtype=torch.bool)
    if k > 0:
        mask[torch.argsort(noise, descending=True)[:k]] = True
    return mask
