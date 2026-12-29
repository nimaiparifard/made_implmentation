"""Quick ideas that are combined with DIVERGE-1's pool (5 SAGE members, one per LoRA init).

Every idea works on the cached LoRA embeddings of made.core.Task and uses ONLY the train labels for fitting.
Configurations are selected on validation accuracy (never on test).
Ensemble convention (same as made.core): 'uniform' = mean of logits.
"""
import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F

from made.core import DEV, build_encoder, set_all_seeds, train_loop, acc, macro_f1, pool_diverge1, build_pool, MLP


# ----------------------------------------------------------------------------- helpers
def edge_index(task):
    from structure_refinement.denoise_utils import full_edge_index
    return full_edge_index(task.und).to(DEV)


def graph_arg(task):
    """graph argument of the SAGE members: a sparse adjacency when made.core.SPARSE_AGG is on (no [E, F] message tensor; same result, see core.agg_graph),
    otherwise the plain edge_index"""
    from made import core
    return core.agg_graph(edge_index(task), task.n, 'SAGE')


def sym_adj(task, self_loops=False):
    n = task.n
    A = torch.zeros(n, n, device=DEV)
    A[task.und[0], task.und[1]] = 1
    A[task.und[1], task.und[0]] = 1
    if self_loops:
        A += torch.eye(n, device=DEV)
    d = A.sum(1).clamp(min=1) ** -0.5
    return d[:, None] * A * d[None, :]


def sparse_sym_adj(task, self_loops=True):
    """D^-1/2 (A+I) D^-1/2 as a SPARSE tensor (the dense n x n version needs 1.5 GB on PubMed); supports S @ x"""
    n = task.n
    u = task.und.to(DEV)
    ar = torch.arange(n, device=DEV)
    row = torch.cat([u[0], u[1]] + ([ar] if self_loops else []))
    col = torch.cat([u[1], u[0]] + ([ar] if self_loops else []))
    idx = torch.stack([row, col])
    A = torch.sparse_coo_tensor(idx, torch.ones(idx.shape[1], device=DEV), (n, n)).coalesce()
    idx, v = A.indices(), torch.ones(A.indices().shape[1], device=DEV)             # duplicates (u both directions) collapsed to weight 1
    d = torch.bincount(idx[0], minlength=n).float().clamp(min=1) ** -0.5
    return torch.sparse_coo_tensor(idx, d[idx[0]] * v * d[idx[1]], (n, n)).coalesce()


def score(task, logits):
    p = logits.argmax(1)
    return dict(val=acc(p, task.y, task.masks[1]), test=acc(p, task.y, task.masks[2]),
                f1=macro_f1(p, task.y, task.masks[2], task.C))


def mean_logits(L):
    return sum(L) / len(L)


def train_sage(task, x, seed, model=None, fwd=None):
    hp = task.hp('SAGE')
    set_all_seeds(seed)
    ei = graph_arg(task)
    m = (model or build_encoder('SAGE', x.shape[1], task.C, hp)).to(DEV)
    return train_loop(m, fwd or (lambda mm: mm(x, ei)), task.y, task.masks, hp, seed)['logits'].to(DEV)


def d1_members(task):
    L, _ = build_pool(task, pool_diverge1(task.inits), verbose=False)
    return L


# ----------------------------------------------------------------------------- I1: Correct & Smooth (Huang et al. 2021)
def correct_and_smooth(task, base_logits, S, a1, a2, s, iters=50):
    tr = task.masks[0]
    P = F.softmax(base_logits, 1)
    Y = F.one_hot(task.y, task.C).float()
    E0 = torch.zeros_like(P)
    E0[tr] = Y[tr] - P[tr]
    E = E0.clone()
    for _ in range(iters):
        E = (1 - a1) * E0 + a1 * (S @ E)
    G0 = P + s * E
    G0[tr] = Y[tr]
    G = G0.clone()
    for _ in range(iters):
        G = (1 - a2) * G0 + a2 * (S @ G)
    return G


def i1_cs(task, L):
    S = sym_adj(task)
    base = mean_logits(L)
    rows = []
    for a1, a2, s in itertools.product((0.5, 0.8), (0.3, 0.5, 0.7, 0.9), (0.0, 1.0)):
        G = correct_and_smooth(task, base, S, a1, a2, s)
        rows.append(dict(config=f'a1={a1},a2={a2},s={s}', **score(task, G)))
    return rows


# ----------------------------------------------------------------------------- I2: confidence (entropy)-weighted ensemble
def entropy_ensemble(L, T):
    st = torch.stack(L)                                   # [M,N,C]
    p = F.softmax(st, 2)
    H = -(p * torch.log(p + 1e-9)).sum(2)                 # [M,N]
    w = F.softmax(-H / T, 0)
    return (w[..., None] * st).sum(0)


def i2_entropy(task, L):
    return [dict(config=f'T={T}', **score(task, entropy_ensemble(L, T))) for T in (0.05, 0.1, 0.2, 0.5, 1.0)]


# ----------------------------------------------------------------------------- I3: early fusion of all LoRA-init embeddings
def i3_fusion(task, seeds=(0, 1, 2)):
    x = torch.cat([task.embs[i] for i in task.inits], 1).to(DEV)
    return [train_sage(task, x, task.seed * 100 + 50 + g) for g in seeds]


# ----------------------------------------------------------------------------- I4: post-processing of LLM embeddings (all-but-the-top)
def abtt(e, d):
    e = e - e.mean(0, keepdim=True)
    if d == 0:
        return e
    _, _, Vh = torch.linalg.svd(e, full_matrices=False)
    V = Vh[:d]
    return e - (e @ V.T) @ V


def i4_abtt(task, ds=(2, 5)):
    return {d: [train_sage(task, abtt(task.embs[i].to(DEV), d), task.seed * 100 + 60 + k) for k, i in enumerate(task.inits)]
            for d in ds}


# ----------------------------------------------------------------------------- I5: decoupled propagation members (APPNP / SIGN)
class APPNPNet(nn.Module):
    def __init__(self, din, dh, C, dropout, K=10, alpha=0.1):
        super().__init__()
        from torch_geometric.nn import APPNP
        self.l1, self.l2, self.p = nn.Linear(din, dh), nn.Linear(dh, C), dropout
        self.prop = APPNP(K, alpha)

    def forward(self, x, ei):
        h = self.l2(F.dropout(F.relu(self.l1(F.dropout(x, self.p, self.training))), self.p, self.training))
        return self.prop(h, ei)


def i5_prop(task):
    hp = task.hp('SAGE')
    S = sparse_sym_adj(task, self_loops=True)
    appnp, sign = [], []
    for k, i in enumerate(task.inits):
        x = task.embs[i].to(DEV)
        m = APPNPNet(x.shape[1], hp['hidden_dim'], task.C, hp['dropout'])
        appnp.append(train_sage(task, x, task.seed * 100 + 70 + k, model=m))
        xs = torch.cat([x, S @ x, S @ (S @ x)], 1)
        mm = MLP(xs.shape[1], hp['hidden_dim'], task.C, 2, hp['dropout'])
        sign.append(train_sage(task, xs, task.seed * 100 + 75 + k, model=mm, fwd=lambda q, xs=xs: q(xs)))
    return appnp, sign


# ----------------------------------------------------------------------------- I6: negative-correlation joint training
def i6_ncl(task, lam, seed):
    hp = task.hp('SAGE')
    set_all_seeds(seed)
    ei = graph_arg(task)
    xs = [task.embs[i].to(DEV) for i in task.inits]
    ms = nn.ModuleList(build_encoder('SAGE', x.shape[1], task.C, hp) for x in xs).to(DEV)
    opt = torch.optim.Adam(ms.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    tr, va, _ = task.masks
    best_v, best, bad = -1, None, 0
    for ep in range(int(hp['epochs'])):
        ms.train(); opt.zero_grad()
        out = [m(x, ei) for m, x in zip(ms, xs)]
        P = torch.stack([F.softmax(o, 1) for o in out])
        pb = P.mean(0).detach()
        ce = sum(F.cross_entropy(o[tr], task.y[tr]) for o in out)
        pen = sum(((p - pb) ** 2).sum(1).mean() for p in P)
        (ce - lam * pen).backward(); opt.step()
        ms.eval()
        with torch.no_grad():
            out = [m(x, ei) for m, x in zip(ms, xs)]
            v = acc(mean_logits(out).argmax(1), task.y, va)
        if v > best_v:
            best_v, best, bad = v, [o.detach().clone() for o in out], 0
        else:
            bad += 1
            if bad >= int(hp['early_stop']):
                break
    return best


# ----------------------------------------------------------------------------- I7: ensemble self-distillation (born-again / GLNN style)
def i7_distill(task, teacher_logits, beta, tau, seed):
    hp = task.hp('SAGE')
    ei = graph_arg(task)
    tr = task.masks[0]
    T = F.softmax(teacher_logits / tau, 1).detach()
    out = []
    for k, i in enumerate(task.inits):
        x = task.embs[i].to(DEV)
        set_all_seeds(seed + k)
        m = build_encoder('SAGE', x.shape[1], task.C, hp).to(DEV)
        opt = torch.optim.Adam(m.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
        best_v, best, bad = -1, None, 0
        for ep in range(int(hp['epochs'])):
            m.train(); opt.zero_grad()
            o = m(x, ei)
            loss = F.cross_entropy(o[tr], task.y[tr]) + beta * tau ** 2 * F.kl_div(F.log_softmax(o / tau, 1), T, reduction='batchmean')
            loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                o = m(x, ei)
                v = acc(o.argmax(1), task.y, task.masks[1])
            if v > best_v:
                best_v, best, bad = v, o.detach().clone(), 0
            else:
                bad += 1
                if bad >= int(hp['early_stop']):
                    break
        out.append(best)
    return out


# ----------------------------------------------------------------------------- I8: Caruana greedy ensemble selection over a library
def caruana(task, library, steps=25):
    va = task.masks[1]
    P = [F.log_softmax(l, 1) for l in library]
    chosen, cur = [], None
    for _ in range(steps):
        best_s, best_j = None, None
        for j, p in enumerate(P):
            cand = p if cur is None else (cur * len(chosen) + p) / (len(chosen) + 1)
            s = -F.nll_loss(cand[va], task.y[va]).item()
            if best_s is None or s > best_s:
                best_s, best_j = s, j
        cur = P[best_j] if cur is None else (cur * len(chosen) + P[best_j]) / (len(chosen) + 1)
        chosen.append(best_j)
    return cur, chosen
