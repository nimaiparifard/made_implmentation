"""
MAD-E core: one place that builds every ensemble member of the four MAD-E stages and
ensembles their logits with the existing adaptive ensemble (ensemble.ensemble_gnns_learning).

Stages (made_report/diverg2.txt)
  S1  parallel multi-init LoRA training      -> cost only (scripts/run_lora_init_parallel.bat)
  S2  heterogeneous GNN encoders             -> Spec.enc   in ENCODERS (SAGE/GCN/GAT/GIN/TransformerConv/MLP)
  S3  structure refinement (noisy-edge cut)  -> Spec.view  'ref|<detector>|<alpha>|<p>'
  S4  single -> multi-relation conversion    -> Spec.view  'rel|<method>' (+ enc in REL_MODELS)

A member is a `Spec(init, enc, view)`; training it yields full-graph logits [N, C] which are cached on
disk, so every experiment re-uses members instead of re-training them.

Split / leakage convention (same as multi_relation_tag_convertor/run_lora.py and the DIVERGE pipeline):
the LoRA adapter / embedding cache of seed s was fine-tuned on the seed-s 60/20/20 split, so every
member of seed s is trained and evaluated on exactly that split, and the ensemble head is selected on
VALIDATION accuracy (select_split='val'); test nodes are never used for any choice.  Accuracies are in %.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import os
import re
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

for _s in (sys.stdout, sys.stderr):      # the ensemble code prints non-ASCII symbols
    try:
        _s.reconfigure(encoding='utf-8')
    except Exception:
        pass

DEV = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
INITS = ['pissa', 'orthogonal', 'gaussian', 'loftq', 'eva']
ENCODERS = ['SAGE', 'GCN', 'GAT', 'GIN', 'TransformerConv', 'MLP']
DIAG_ENCODERS = ['SAGE', 'GCN', 'GAT', 'GIN', 'TransformerConv']   # init k <-> encoder k (same cost as DIVERGE-1)
REL_MODELS = ['rgcn', 'attn', 'union_gcn']
DEFAULT_REL_METHOD = 'topo+knn+ppr'
DEFAULT_REFINE = dict(detector='hybrid', alpha=0.5, p=10.0)
TUNED_DIR = os.path.join(ROOT, 'made', 'tuned')
RESULT_DIR = os.path.join(ROOT, 'made', 'results')
MEMBER_DIR = os.path.join(ROOT, 'artifacts', 'made_members')
REL_HP = dict(hidden_dim=128, num_layers=2, dropout=0.5, lr=0.01, weight_decay=5e-4, epochs=200, early_stop=50,
              batch_norm=0)
LP_HP = dict(hidden=256, epochs=300, lr=0.001, dropout=0.0)     # link predictor, tuned in structure_refinement


# ------------------------------------------------------------------------------------ helpers
def slug(s: str) -> str:
    return re.sub(r'[^A-Za-z0-9.]+', '-', str(s)).strip('-')


def set_all_seeds(seed: int):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def acc(pred, y, mask):
    return round((pred[mask] == y[mask]).float().mean().item() * 100.0, 2)


def macro_f1(pred, y, mask, C):
    from sklearn.metrics import f1_score
    return round(100.0 * f1_score(y[mask].cpu().numpy(), pred[mask].cpu().numpy(), average='macro'), 2)


def append_csv(path: str, rows):
    """Append dict rows to a CSV (creates it; unions columns if the schema grew)."""
    rows = [rows] if isinstance(rows, dict) else list(rows)
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = pd.DataFrame(rows)
    if os.path.exists(path):
        old = pd.read_csv(path)
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(path, index=False)


def base_parser(desc: str):
    import argparse
    p = argparse.ArgumentParser(description=desc)
    p.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    p.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    p.add_argument('--llm', default='llama_3.2_1B')
    p.add_argument('--inits', nargs='+', default=INITS)
    p.add_argument('--ensembles', nargs='+', default=['uniform', 'learnable'],
                   help="ensemble weight approaches (uniform learnable learnable_classes learnable_per_classes)")
    p.add_argument('--lp_repeats', type=int, default=3, help='repeats of the out-of-fold link predictor (3 = paper setting)')
    p.add_argument('--out', default=RESULT_DIR)
    p.add_argument('--force', action='store_true', help='re-train cached members')
    p.add_argument('--quick', action='store_true', help='smoke test: 1 seed, 2 inits, 1 link-predictor repeat')
    return p


def apply_quick(a):
    if getattr(a, 'quick', False):
        a.seeds, a.inits, a.lp_repeats, a.ensembles = a.seeds[:1], a.inits[:2], 1, ['uniform']
    return a


# ------------------------------------------------------------------------------------ member spec
@dataclass(frozen=True)
class Spec:
    init: str
    enc: str = 'SAGE'
    view: str = 'orig'            # 'orig' | 'ref|det|alpha|p' | 'rel|method' | 'refrel|det|alpha|p|method'
    gseed: int = 0                # extra GNN-init seed offset (E4 equal-member-count control)

    def key(self):
        return f"{self.init}__{self.enc}__{slug(self.view)}__g{self.gseed}"

    def kind(self):
        return self.view.split('|')[0]


def ref_view(det=None, alpha=None, p=None):
    d = DEFAULT_REFINE
    return f"ref|{det or d['detector']}|{d['alpha'] if alpha is None else alpha}|{d['p'] if p is None else p}"


def rel_view(method=DEFAULT_REL_METHOD, refine=None, order='refine_first'):
    """refine=None -> relations from the raw topology; else relations from the refined topology.
    order='convert_first' denoises only the topology layer AFTER converting (E9)."""
    if refine is None:
        return f"rel|{method}"
    det, alpha, p = refine
    return f"{'refrel' if order == 'refine_first' else 'relref'}|{det}|{alpha}|{p}|{method}"


def inject_special(und, n, y, emb, rate, kind, seed, topk=30):
    """Two harder noise models than uniform random pairs (labels only decide validity, never the score):
       kind='hard' : inter-class pairs (u, v) with v among the `topk` embedding-nearest neighbours of u
                     (semantically plausible but wrong edges, the worst case for similarity-based detectors)
       kind='hub'  : random u linked to a hub v drawn proportionally to degree (preferential-attachment noise)
    Returns (noisy undirected edge list [2,E'], is_injected [E'])."""
    rng = np.random.default_rng(seed)
    e0 = und.shape[1]
    n_add = int(round(rate * e0))
    existing = set((und[0] * n + und[1]).tolist())
    yv = y.numpy()
    deg = np.bincount(np.concatenate([und[0].numpy(), und[1].numpy()]), minlength=n).astype(float)
    if kind == 'hard':
        z = F.normalize(emb.float(), dim=1).to(DEV)
        nb = (z @ z.T).fill_diagonal_(-2).topk(topk, dim=1).indices.cpu().numpy()
    added = []
    guard = 0
    while len(added) < n_add and guard < 200:
        guard += 1
        us = rng.integers(0, n, size=n_add * 2)
        for u in us.tolist():
            if kind == 'hard':
                v = int(nb[u, rng.integers(0, topk)])
                if yv[u] == yv[v]:
                    continue
            else:
                v = int(rng.choice(n, p=deg / deg.sum()))
            a, b = (u, v) if u < v else (v, u)
            if a == b or a * n + b in existing:
                continue
            existing.add(a * n + b)
            added.append((a, b))
            if len(added) == n_add:
                break
    add = torch.tensor(added, dtype=torch.long).t()
    return torch.cat([und, add], 1), torch.cat([torch.zeros(e0, dtype=torch.bool), torch.ones(add.shape[1], dtype=torch.bool)])


# ------------------------------------------------------------------------------------ task
class Task:
    """All data of one (dataset, llm, seed): graph + split of that seed, the init embeddings, caches."""

    def __init__(self, dataset: str, llm: str, seed: int, inits=INITS, lp_repeats: int = 3, force: bool = False):
        from common import load_graph_dataset_for_tape
        from config import setup_finetuning_cfg
        from dataset.data_utils import load_init_embedding
        from gnns.gnn_mtrainer import resolve_path_prefix
        from structure_refinement.denoise_utils import unique_undirected
        self.dataset, self.llm, self.seed, self.force, self.lp_repeats = dataset, llm, seed, force, lp_repeats
        self.dir = os.path.join(MEMBER_DIR, dataset, llm, f'seed{seed}')
        os.makedirs(self.dir, exist_ok=True)
        data, self.C, texts = load_graph_dataset_for_tape(dataset, DEV, re_split=1, path_prefix=resolve_path_prefix(),
                                                           seed=seed)
        data.y = data.y.squeeze()
        self.data, self.texts, self.n = data, list(texts), data.y.shape[0]
        self.y = data.y.to(DEV)
        self.masks = tuple(m.to(DEV) for m in (data.train_mask, data.val_mask, data.test_mask))
        self.und = unique_undirected(data.edge_index)
        cfg = setup_finetuning_cfg(dataset, llm, 'lora')
        self.embs, self.inits = {}, []
        for i in inits:
            try:
                e, _ = load_init_embedding(cfg, i, seed=seed)
                self.embs[i] = e.float().cpu()
                self.inits.append(i)
            except FileNotFoundError as ex:
                print(f"[task] skip init {i}: {str(ex).splitlines()[0]}")
        if not self.inits:
            raise FileNotFoundError(f"no embedding cache for {dataset}/{llm}/seed{seed}")
        self._noise, self._scores, self._hp = {}, {}, {}

    # ---- noisy graph (E6): 'none' | 'random:0.2' | 'inter_class:0.4'
    def graph(self, noise: str = 'none'):
        """(und [2,E] u<v, is_injected [E]) for a noise tag; injected edges are ground truth for detection."""
        if noise not in self._noise:
            from structure_refinement.denoise_utils import inject_noise
            if noise == 'none':
                self._noise[noise] = (self.und, torch.zeros(self.und.shape[1], dtype=torch.bool))
            else:
                kind, rate = noise.split(':')
                if kind in ('hard', 'hub'):
                    self._noise[noise] = inject_special(self.und, self.n, self.y.cpu(), self.embs[self.inits[0]],
                                                        float(rate), kind, self.seed)
                else:
                    self._noise[noise] = inject_noise(self.und, self.n, self.y.cpu(), float(rate), kind=kind,
                                                      seed=self.seed)
        return self._noise[noise]

    def z(self, init):
        """Label-free standardised embedding (as in multi_relation_tag_convertor/run_lora.py)."""
        e = self.embs[init].numpy()
        return (e - e.mean(0)) / (e.std(0) + 1e-6)

    # ---- noisy-edge scores, cached: cosine / structure (out-of-fold link prediction) / jaccard
    def edge_scores(self, init, noise='none'):
        key = (init, noise)
        if key in self._scores:
            return self._scores[key]
        path = os.path.join(self.dir, f"scores__{init}__{slug(noise)}__r{self.lp_repeats}.pt")
        if os.path.exists(path) and not self.force:
            self._scores[key] = torch.load(path, weights_only=False)
            return self._scores[key]
        from structure_refinement.noise_detectors import cosine_scores, jaccard_scores, link_prediction_scores
        und, _ = self.graph(noise)
        emb = self.embs[init]
        t = time.time()
        cos = cosine_scores(und, emb)
        lp = link_prediction_scores(und, emb, self.n, folds=5, repeats=self.lp_repeats, seed=self.seed, **LP_HP)
        out = dict(cosine=cos, structure=1.0 - lp['mean'], time=time.time() - t)
        try:
            out['jaccard'] = jaccard_scores(und, self.data.x.cpu())
        except Exception:
            pass
        torch.save(out, path)
        self._scores[key] = out
        return out

    def noise_score(self, init, noise, detector, alpha):
        """Per-edge noise score of a detector (higher = more likely noisy)."""
        from structure_refinement.noise_detectors import combine, random_scores
        und, _ = self.graph(noise)
        sc = self.edge_scores(init, noise)
        if detector == 'cosine':
            return sc['cosine']
        if detector == 'structure':
            return sc['structure']
        if detector == 'hybrid':
            return combine(sc['structure'], sc['cosine'], float(alpha))
        if detector == 'jaccard':
            return sc['jaccard']
        if detector == 'random':
            return random_scores(und.shape[1], seed=self.seed)
        raise ValueError(detector)

    def refined_und(self, init, noise, detector, alpha, p):
        """Undirected edge list after removing the p% noisiest edges, plus the removal mask."""
        from structure_refinement.noise_detectors import top_percent_mask
        und, _ = self.graph(noise)
        rm = top_percent_mask(self.noise_score(init, noise, detector, alpha), float(p))
        return und[:, ~rm], rm

    # ---- hyperparameters
    def hp(self, enc):
        if enc in self._hp:
            return self._hp[enc]
        if enc in REL_MODELS:
            hp = dict(REL_HP)
        else:
            from gnns.gnn_mtrainer import set_mgnn_cfg
            cfg = set_mgnn_cfg(self.dataset, supervised=True, seed=self.seed, llm_name=self.llm,
                               gnn_model_name={'MLP': 'SAGE', 'RevGAT': 'GAT'}.get(enc, enc))
            hp = dict(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers, dropout=cfg.dropout, lr=cfg.lr,
                      weight_decay=cfg.weight_decay, epochs=cfg.epochs, early_stop=cfg.early_stop,
                      batch_norm=int(cfg.batch_norm))
            hp['source'] = os.path.basename(cfg.hp_source)
        tuned = os.path.join(TUNED_DIR, f"hp_{self.dataset}_{self.llm}_{enc}.json")
        if os.path.exists(tuned):
            hp.update(json.load(open(tuned))['best'])
            hp['source'] = os.path.basename(tuned)
        self._hp[enc] = hp
        return hp


# ------------------------------------------------------------------------------------ models
class MLP(nn.Module):
    """STAGE's graph-free ensemble member (ignores edge_index)."""

    def __init__(self, din, dh, dout, n_layers=2, dropout=0.5):
        super().__init__()
        dims = [din] + [dh] * (n_layers - 1) + [dout]
        self.lins = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
        self.p = dropout

    def forward(self, x, ei=None):
        for i, l in enumerate(self.lins):
            x = l(F.dropout(x, self.p, self.training))
            if i < len(self.lins) - 1:
                x = F.elu(x)
        return x


class _RevBlock(nn.Module):
    """One reversible RevGAT block (half of the channels): LayerNorm -> ReLU -> shared dropout mask -> GATConv."""

    def __init__(self, channels, heads):
        super().__init__()
        from torch_geometric.nn import GATConv
        self.norm = nn.LayerNorm(channels, elementwise_affine=True)
        self.conv = GATConv(channels, channels // heads, heads=heads)

    def forward(self, x, edge_index, mask=None):
        x = self.norm(x).relu()
        if self.training and mask is not None:
            x = x * mask
        return self.conv(x, edge_index)


class RevGAT(nn.Module):
    """Reversible graph attention network (RevGAT, Li et al. 2021 'Training Graph Neural Networks with 1000 Layers'):
    Linear -> n_layers x GroupAddRev(block) -> LayerNorm -> ReLU -> Dropout -> Linear. Built on PyG's GroupAddRev, which
    recomputes activations in the backward pass (memory-efficient reversible connections)."""

    def __init__(self, din, dh, dout, n_layers=2, dropout=0.5, num_groups=2, heads=2):
        super().__init__()
        from torch_geometric.nn import GroupAddRev
        step = num_groups * heads
        dh = max(step, (int(dh) // step) * step)                  # hidden size divisible by groups x heads
        self.dropout = dropout
        self.lin1 = nn.Linear(din, dh)
        self.lin2 = nn.Linear(dh, dout)
        self.norm = nn.LayerNorm(dh, elementwise_affine=True)
        self.convs = nn.ModuleList([GroupAddRev(_RevBlock(dh // num_groups, heads), num_groups=num_groups)
                                    for _ in range(max(int(n_layers), 2))])

    def forward(self, x, edge_index):
        x = self.lin1(x)
        mask = None
        if self.training and self.dropout > 0:                  # one dropout mask shared by all blocks (needed for reversibility)
            mask = torch.zeros_like(x).bernoulli_(1 - self.dropout).requires_grad_(False) / (1 - self.dropout)
        for conv in self.convs:
            x = conv(x, edge_index, mask)
        x = F.dropout(self.norm(x).relu(), p=self.dropout, training=self.training)
        return self.lin2(x)


def build_encoder(enc, din, C, hp):
    from common import GNNEncoder
    if enc == 'RevGAT':                     # the real reversible GAT (not the GAT stand-in)
        return RevGAT(din, hp['hidden_dim'], C, hp['num_layers'], hp['dropout'])
    if enc == 'MLP':
        return MLP(din, hp['hidden_dim'], C, hp['num_layers'], hp['dropout'])
    # GAT = STAGE's RevGAT stand-in (GAT + residual + normalisation; see STAGE/README.md)
    return GNNEncoder(din, hp['hidden_dim'], C, n_layers=hp['num_layers'], gnn_type=enc, dropout=hp['dropout'],
                      batch_norm=int(hp['batch_norm']), residual_conn=1 if enc == 'GAT' else 0)


def _mr():
    """Import multi_relation_tag_convertor modules (they use top-level imports)."""
    d = os.path.join(ROOT, 'multi_relation_tag_convertor')
    if d not in sys.path:
        sys.path.append(d)
    import relations, models, new_relations   # noqa: E401
    return relations, models, new_relations


def train_loop(model, fwd, y, masks, hp, seed):
    """Full-batch training with validation-based epoch selection. Returns best-val-epoch logits."""
    tr, va, te = masks
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    best_v, best_t, best, bad, ep = -1.0, 0.0, None, 0, 0
    t0 = time.time()
    for ep in range(1, int(hp['epochs']) + 1):
        model.train(); opt.zero_grad()
        F.cross_entropy(fwd(model)[tr], y[tr]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = fwd(model)
            pred = out.argmax(1)
            v, t = acc(pred, y, va), acc(pred, y, te)
        if v > best_v:
            best_v, best_t, best, bad = v, t, out.detach().float().clone(), 0
        else:
            bad += 1
            if bad >= int(hp['early_stop']):
                break
    return dict(logits=best.cpu(), val=best_v, test=best_t, epochs=ep, time=time.time() - t0,
                peak_mb=(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0.0)


# ------------------------------------------------------------------------------------ members
def _graph_for(task: Task, spec: Spec, noise: str):
    """Edge list (undirected [2,E]) that the member's view uses + extra info."""
    parts = spec.view.split('|')
    k = parts[0]
    if k in ('orig', 'rel'):
        return task.graph(noise)[0]
    if k in ('ref', 'refrel'):
        det, alpha, p = parts[1], float(parts[2]), float(parts[3])
        return task.refined_und(spec.init, noise, det, alpha, p)[0]
    if k == 'relref':
        return task.graph(noise)[0]          # relations are built on the raw topology first
    raise ValueError(spec.view)


SPARSE_AGG = False          # set by made_staged.export_axis: SAGE / GIN aggregate with a sparse matmul instead of an [E, F] message tensor


def agg_graph(ei, n, enc):
    """Graph argument of an encoder.  SAGE and GIN aggregate the RAW node features, so with an edge_index PyG materialises an [E, F] message tensor
    (WikiCS: 432k edges x 2048 features = 3.5 GB per layer-1 forward, 17 GB for the 10240-dim fusion input).  A torch_sparse SparseTensor gives the same
    result (same mean / sum over the same edges, duplicates included; checked: logits differ by ~1e-7, gradients by ~1e-8) with only an [N, F] result."""
    if not SPARSE_AGG or enc not in ('SAGE', 'GIN'):
        return ei
    from torch_sparse import SparseTensor
    return SparseTensor(row=ei[1], col=ei[0], sparse_sizes=(n, n))


def train_member(task: Task, spec: Spec, noise: str = 'none') -> dict:
    """Train (or load from cache) one ensemble member. Returns dict(logits,val,test,time,epochs,peak_mb,...)."""
    from structure_refinement.denoise_utils import full_edge_index
    hp = task.hp(spec.enc)
    htag = hashlib.md5(json.dumps({k: hp[k] for k in sorted(hp) if k != 'source'}, sort_keys=True).encode()).hexdigest()[:6]
    path = os.path.join(task.dir, f"m__{spec.key()}__{slug(noise)}__{htag}.pt")
    if os.path.exists(path) and not task.force:
        return torch.load(path, weights_only=False)

    seed = task.seed * 100 + spec.gseed
    set_all_seeds(seed)
    kind, parts = spec.kind(), spec.view.split('|')
    t_pre = time.time()
    y, masks = task.y, task.masks
    if kind in ('orig', 'ref'):
        x = task.embs[spec.init].to(DEV)
        ei = full_edge_index(_graph_for(task, spec, noise)).to(DEV)
        model = build_encoder(spec.enc, x.shape[1], task.C, hp).to(DEV)
        pre = time.time() - t_pre
        n_edges = int(ei.shape[1] // 2)
        g = agg_graph(ei, x.shape[0], spec.enc)
        res = train_loop(model, lambda m: m(x, g), y, masks, hp, seed)
        res['n_edges'] = n_edges
    else:                                   # relation members (S4)
        relations, models, _ = _mr()
        method = parts[-1]
        und = _graph_for(task, spec, noise)
        ei0 = full_edge_index(und)
        Z = task.z(spec.init)
        if method in ('consensus', 'init_stability', 'topics'):
            from new_relations import convert_new
            R = convert_new(method, ei0, Z, task.texts, task.n, embs={i: task.z(i) for i in task.inits}, seed=task.seed)
        else:
            R = relations.convert(method, ei0, Z, task.texts, task.n, seed=task.seed)
        if kind == 'relref':                # convert first, then denoise the topology layer only
            from structure_refinement.noise_detectors import top_percent_mask
            und_c, _ = task.graph(noise)
            rm = top_percent_mask(task.noise_score(spec.init, noise, parts[1], float(parts[2])), float(parts[3]))
            first = next(iter(R))
            R[first] = full_edge_index(und_c[:, ~rm])
        names = list(R)
        x = torch.tensor(Z, dtype=torch.float32, device=DEV)
        ei = torch.cat([R[k] for k in names], 1).to(DEV)
        et = torch.cat([torch.full((R[k].shape[1],), i) for i, k in enumerate(names)]).to(DEV)
        model = models.MODELS[spec.enc](x.shape[1], hp['hidden_dim'], task.C, len(names), p=hp['dropout']).to(DEV)
        pre = time.time() - t_pre
        res = train_loop(model, lambda m: m(x, ei, et), y, masks, hp, seed)
        res['n_edges'] = int(ei.shape[1] // 2)
        res['relations'] = {k: int(R[k].shape[1] // 2) for k in names}
    res['pre_time'] = pre
    res['spec'] = dict(init=spec.init, enc=spec.enc, view=spec.view, gseed=spec.gseed, noise=noise)
    torch.save(res, path)
    del model
    return res


def build_pool(task: Task, specs, noise: str = 'none', verbose=True):
    """Train/load every spec -> (logits list on DEV, member info rows)."""
    logits, rows = [], []
    for s in specs:
        if s.init not in task.embs:
            continue
        r = train_member(task, s, noise)
        logits.append(r['logits'].to(DEV))
        rows.append(dict(init=s.init, enc=s.enc, view=s.view, gseed=s.gseed, val=r['val'], test=r['test'],
                         train_time=r['time'], pre_time=r.get('pre_time', 0.0), epochs=r['epochs'],
                         n_edges=r.get('n_edges', np.nan)))
        if verbose:
            print(f"    member {s.init:10s} {s.enc:16s} {s.view:34s} val {r['val']:5.2f} test {r['test']:5.2f} "
                  f"({r['time']:.1f}s)", flush=True)
    return logits, rows


# ------------------------------------------------------------------------------------ pools
def pool_diverge1(inits):
    """DIVERGE-1: SAGE on every LoRA-init embedding, original graph."""
    return [Spec(i, 'SAGE', 'orig') for i in inits]


def pool_made(inits, s2=True, s3=True, s4=True, refine=None, rel_method=None, rel_model='rgcn', order='refine_first',
                  grid=False):
    """MAD-E pool. Each stage toggles one ingredient:
       S2 -> encoder per init (diag, same cost as D1; grid=True uses every init x encoder)
       S3 -> members read the refined graph
       S4 -> one extra relation member (RGCN on the multiplex converted from the (refined) graph) per init"""
    ref = refine or (DEFAULT_REFINE['detector'], DEFAULT_REFINE['alpha'], DEFAULT_REFINE['p'])
    base_view = ref_view(*ref) if s3 else 'orig'
    specs = []
    for k, i in enumerate(inits):
        encs = (ENCODERS if grid else [DIAG_ENCODERS[k % len(DIAG_ENCODERS)]]) if s2 else ['SAGE']
        specs += [Spec(i, e, base_view) for e in encs]
    if s4:
        m = rel_method or DEFAULT_REL_METHOD
        v = rel_view(m, ref if s3 else None, order)
        specs += [Spec(i, rel_model, v) for i in inits]
    return specs


# ------------------------------------------------------------------------------------ ensemble
def ensemble(task: Task, logits_list, approaches=('uniform', 'learnable'), select_split='val'):
    """Adaptive DIVERGE ensemble of precomputed logits. Returns {approach: dict(test, val, f1, params)}.
    The head's hyperparameters / epoch are selected on `select_split` (default validation)."""
    from ensemble.ensemble_gnns_learning import tune_ensemble_hyperparameter
    out = {}
    for ea in approaches:
        if ea == 'single_best_val':          # reference: best member on validation
            v = [acc(l.argmax(1), task.y, task.masks[1]) for l in logits_list]
            b = int(np.argmax(v))
            p = logits_list[b].argmax(1)
            out[ea] = dict(test=acc(p, task.y, task.masks[2]), val=v[b], f1=macro_f1(p, task.y, task.masks[2], task.C),
                           params='')
            continue
        with contextlib.redirect_stdout(io.StringIO()):          # the tuner is very chatty
            res, params, _ = tune_ensemble_hyperparameter(
                task.dataset, None, None, does_report_training_process=False, ensemble_approaches=ea, reporter=None,
                llm_name=task.llm, peft_type='lora', visualize_best=False, predictions_list=list(logits_list),
                supervised=True, seed=task.seed, select_split=select_split)
        out[ea] = dict(test=res['test']['accuracy'], val=res['val']['accuracy'], f1=res['test']['macro_f1'],
                       params=json.dumps(params))
    return out


def diversity_stats(task: Task, logits_list):
    """Test-set diversity of a pool: mean member acc, oracle acc, mean pairwise disagreement, mean Q-statistic."""
    te, y = task.masks[2], task.y
    preds = [l.argmax(1)[te] for l in logits_list]
    corr = torch.stack([(p == y[te]) for p in preds]).float()          # [M, T]
    out = dict(mean_member=100 * corr.mean().item(), oracle=100 * (corr.sum(0) > 0).float().mean().item())
    dis, qs = [], []
    for a, b in itertools.combinations(range(len(preds)), 2):
        dis.append((preds[a] != preds[b]).float().mean().item())
        n11 = (corr[a] * corr[b]).sum().item(); n00 = ((1 - corr[a]) * (1 - corr[b])).sum().item()
        n10 = (corr[a] * (1 - corr[b])).sum().item(); n01 = ((1 - corr[a]) * corr[b]).sum().item()
        d = n11 * n00 + n01 * n10
        qs.append((n11 * n00 - n01 * n10) / d if d > 0 else 1.0)
    out['disagreement'] = 100 * float(np.mean(dis)) if dis else 0.0
    out['q_stat'] = float(np.mean(qs)) if qs else 1.0
    return out


def run_pool(task: Task, name: str, specs, approaches, noise='none', extra=None, with_div=True):
    """Train/load a pool, ensemble it, return flat result rows (one per ensemble approach)."""
    t = time.time()
    logits, members = build_pool(task, specs, noise)
    if not logits:
        return []
    ens = ensemble(task, logits, approaches)
    div = diversity_stats(task, logits) if with_div and len(logits) > 1 else {}
    cost_members = sum(m['train_time'] + m['pre_time'] for m in members)
    rows = []
    for ea, r in ens.items():
        rows.append(dict(dataset=task.dataset, llm=task.llm, seed=task.seed, pool=name, noise=noise, ensemble=ea,
                         n_members=len(logits), test_acc=r['test'], val_acc=r['val'], test_f1=r['f1'],
                         best_member_val=max(m['val'] for m in members),
                         best_member_test_by_val=members[int(np.argmax([m['val'] for m in members]))]['test'],
                         mean_member_test=float(np.mean([m['test'] for m in members])),
                         member_cost_sec=cost_members, wall_sec=time.time() - t, **div, **(extra or {})))
    return rows


def load_tasks(a):
    """Yield Task objects for the CLI args (skips combos without caches)."""
    for ds in a.datasets:
        for s in a.seeds:
            try:
                yield Task(ds, a.llm, s, inits=a.inits, lp_repeats=a.lp_repeats, force=a.force)
            except FileNotFoundError as e:
                print(f"[skip] {ds} seed {s}: {e}")


def load_tuned(kind: str, dataset: str, llm: str):
    """Tuned stage-3/4 choices (made/tuned/stage{3,4}_<dataset>_<llm>.json) or None."""
    p = os.path.join(TUNED_DIR, f"{kind}_{dataset}_{llm}.json")
    return json.load(open(p))['best'] if os.path.exists(p) else None


def tuned_refine(dataset, llm):
    t = load_tuned('stage3', dataset, llm)
    return (t['detector'], t['alpha'], t['p']) if t else (DEFAULT_REFINE['detector'], DEFAULT_REFINE['alpha'], DEFAULT_REFINE['p'])


def tuned_rel(dataset, llm):
    t = load_tuned('stage4', dataset, llm)
    return (t['method'], t.get('model', 'rgcn')) if t else (DEFAULT_REL_METHOD, 'rgcn')
