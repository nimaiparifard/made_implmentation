"""Structural-view augmentation: is it better to pick the graph views of an ensemble by DIVERSITY than at random?

library  = 5 LoRA inits x 6 structural views = 30 SAGE members (all trained with the same hyper-parameters, one GNN per member)
views    orig | drop20a, drop20b (20% of the undirected edges removed at random, two draws) | knn10 (cosine kNN graph of the init's embedding, replaces the topology)
         | orig+knn5 (original edges plus 5 nearest neighbours) | ppr10 (top-10 personalised-PageRank neighbours, alpha 0.15; dense n x n, small graphs only)
         The views use only the graph and the node embeddings, never a label of val / test nodes.
selection of a k-member sub-ensemble out of the library (uniform logit mean of the chosen members):
  random      mean over 300 random k-subsets (the expectation of choosing without a criterion)         <- the control the idea has to beat
  accTop      the k members with the best validation accuracy
  accGreedy   forward selection on the ensemble's validation accuracy (Caruana without replacement)
  div         diversity-greedy: start from the best-val member; add the member with the largest mean pairwise DISAGREEMENT to the chosen ones, among members whose
              validation accuracy is within 5 points of the best (the quality floor).  Disagreement is computed on the predictions of ALL nodes (label-free).
  D1          DIVERGE-1 (the 5 inits on the original graph), for reference
Everything is selected on validation / label-free; test is only read out.   Rows -> results/struct_views.csv (resumable per unit).
python -m made_research.struct_views.run_struct_views --datasets cora citeseer --seeds 42 43 44 45
"""
import argparse
import gc
import hashlib
import itertools
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from made import core  # noqa: E402
from made.core import DEV, MEMBER_DIR, Task, append_csv, build_encoder, diversity_stats, set_all_seeds, slug, train_loop  # noqa: E402
from made_research import ideas as I  # noqa: E402
from structure_refinement.denoise_utils import full_edge_index, unique_undirected  # noqa: E402

core.SPARSE_AGG = True
OUT = os.environ.get('STRUCT_VIEWS_OUT') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'struct_views.csv')
VIEWS = ['orig', 'drop20a', 'drop20b', 'knn10', 'orig+knn5', 'ppr10']
KS = [3, 5, 8]
DRAWS = 300
FLOOR = 5.0


# ----------------------------------------------------------------------------------------------------------- views
def knn_edges(emb, k):
    z = F.normalize(emb.to(DEV).float(), dim=1)
    sim = z @ z.T
    sim.fill_diagonal_(-2.0)
    idx = sim.topk(k, dim=1).indices.cpu()
    src = torch.arange(emb.shape[0]).repeat_interleave(k)
    del sim, z
    return torch.stack([src, idx.reshape(-1)])


def ppr_edges(und, n, k, alpha=0.15, iters=25):
    assert n <= 8000, 'ppr10 uses a dense n x n matrix; use a smaller graph'
    A = torch.zeros(n, n, device=DEV)
    A[und[0], und[1]] = 1
    A[und[1], und[0]] = 1
    P = A / A.sum(1, keepdim=True).clamp(min=1)
    eye = torch.eye(n, device=DEV)
    Pi = alpha * eye
    for _ in range(iters):
        Pi = alpha * eye + (1 - alpha) * (P @ Pi)
    Pi.fill_diagonal_(-1.0)
    idx = Pi.topk(k, dim=1).indices.cpu()
    del A, P, Pi, eye
    return torch.stack([torch.arange(n).repeat_interleave(k), idx.reshape(-1)])


def view_graph(task, init, view):
    """undirected unique edge list [2, E] (u < v) of one view"""
    und = task.und
    if view == 'orig':
        return und
    if view.startswith('drop20'):
        g = torch.Generator().manual_seed(task.seed * 1000 + (1 if view.endswith('a') else 2))
        keep = torch.rand(und.shape[1], generator=g) >= 0.20
        return und[:, keep]
    if view == 'knn10':
        return unique_undirected(knn_edges(task.embs[init], 10))
    if view == 'orig+knn5':
        return unique_undirected(torch.cat([und, knn_edges(task.embs[init], 5)], 1))
    if view == 'ppr10':                                  # the topology is the same for every init: compute once per task
        if not hasattr(task, '_ppr'):
            task._ppr = unique_undirected(ppr_edges(und, task.n, 10))
        return task._ppr
    raise ValueError(view)


def member(task, init, view):
    hp = task.hp('SAGE')
    htag = hashlib.md5(json.dumps({k: hp[k] for k in sorted(hp) if k != 'source'}, sort_keys=True).encode()).hexdigest()[:6]
    path = os.path.join(task.dir, f'sv__{init}__{slug(view)}__{htag}.pt')
    if os.path.exists(path):
        return torch.load(path, weights_only=False)
    seed = task.seed * 100
    set_all_seeds(seed)
    und = view_graph(task, init, view)
    ei = full_edge_index(und).to(DEV)
    x = task.embs[init].to(DEV)
    model = build_encoder('SAGE', x.shape[1], task.C, hp).to(DEV)
    g = core.agg_graph(ei, x.shape[0], 'SAGE')
    res = train_loop(model, lambda m: m(x, g), task.y, task.masks, hp, seed)
    res['n_edges'] = int(und.shape[1])
    torch.save(res, path)
    del model, x, ei, g
    return res


# ----------------------------------------------------------------------------------------------------------- selection
def pred_matrix(L):
    return torch.stack([l.argmax(1) for l in L])           # [M, N]


def disagree_matrix(P):
    M = P.shape[0]
    D = torch.zeros(M, M)
    for a in range(M):
        D[a] = (P[a][None, :] != P).float().mean(1).cpu()
    return D


def ens_val(t, L, idx):
    return I.score(t, I.mean_logits([L[i] for i in idx]))['val']


def select_div(vals, D, k):
    best = int(np.argmax(vals))
    ok = [i for i in range(len(vals)) if vals[i] >= vals[best] - FLOOR]
    chosen = [best]
    while len(chosen) < k:
        cand = [i for i in ok if i not in chosen]
        if not cand:
            break
        chosen.append(max(cand, key=lambda i: float(D[i, chosen].mean())))
    return chosen


def select_acc_greedy(t, L, vals, k):
    chosen = [int(np.argmax(vals))]
    while len(chosen) < k:
        cand = [i for i in range(len(L)) if i not in chosen]
        chosen.append(max(cand, key=lambda i: (ens_val(t, L, chosen + [i]), vals[i])))
    return chosen


def run_unit(ds, seed):
    t = Task(ds, 'llama_3.2_1B', seed)
    inits = [i for i in t.inits]
    t.dir = os.path.join(MEMBER_DIR, 'struct_views', ds, f'seed{seed}')
    os.makedirs(t.dir, exist_ok=True)
    keys, L, rows = [], [], []
    for i in inits:
        for v in VIEWS:
            r = member(t, i, v)
            keys.append((i, v))
            L.append(r['logits'].to(DEV))
            rows.append(dict(dataset=ds, seed=seed, pool=f'member:{i}:{v}', kind='member', init=i, view=v, k=1, n=1, method='member', val=r['val'], test=r['test'], n_edges=r['n_edges']))
        gc.collect()
        torch.cuda.empty_cache()
    vals = [I.score(t, l)['val'] for l in L]
    P = pred_matrix(L)
    D = disagree_matrix(P)
    rng = np.random.RandomState(seed)

    def add(name, idx, k, **kw):
        sc = I.score(t, I.mean_logits([L[i] for i in idx]))
        dv = diversity_stats(t, [L[i] for i in idx]) if len(idx) > 1 else {}
        sel_dis = float(np.mean([D[a, b] for a, b in itertools.combinations(idx, 2)])) * 100 if len(idx) > 1 else 0.0
        views = [keys[i][1] for i in idx]
        rows.append(dict(dataset=ds, seed=seed, pool=name, kind='pool', k=k, n=len(idx), method='uniform', val=sc['val'], test=sc['test'], f1=sc['f1'],
                         mean_member=dv.get('mean_member', np.nan), disagreement_test=dv.get('disagreement', np.nan), q_stat=dv.get('q_stat', np.nan), oracle=dv.get('oracle', np.nan),
                         disagreement_all=sel_dis, n_views=len(set(views)), n_inits=len(set(keys[i][0] for i in idx)), members=';'.join(f'{keys[i][0]}/{keys[i][1]}' for i in idx), **kw))

    add('D1', [keys.index((i, 'orig')) for i in inits], len(inits))
    for k in KS:
        add(f'accTop-{k}', list(np.argsort(vals)[::-1][:k]), k)
        add(f'accGreedy-{k}', select_acc_greedy(t, L, vals, k), k)
        add(f'div-{k}', select_div(vals, D, k), k)
        draws = [list(rng.choice(len(L), k, replace=False)) for _ in range(DRAWS)]
        sc = [I.score(t, I.mean_logits([L[i] for i in d])) for d in draws]
        dv = [float(np.mean([D[a, b] for a, b in itertools.combinations(d, 2)])) * 100 for d in draws]
        rows.append(dict(dataset=ds, seed=seed, pool=f'random-{k}', kind='pool', k=k, n=k, method='uniform', val=float(np.mean([s['val'] for s in sc])), test=float(np.mean([s['test'] for s in sc])),
                         f1=float(np.mean([s['f1'] for s in sc])), disagreement_all=float(np.mean(dv)), test_sd=float(np.std([s['test'] for s in sc])), draws=DRAWS))
    add('all-uniform', list(range(len(L))), len(L))
    keep = [i for i in range(len(L)) if vals[i] >= max(vals) - FLOOR]
    add('all-screened', keep, len(keep))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    ap.add_argument('--todo', action='store_true')
    a = ap.parse_args()
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    for ds in a.datasets:
        for s in a.seeds:
            if len(done) and ((done.dataset == ds) & (done.seed == s)).any():
                continue
            if a.todo:
                print(ds, s)
                continue
            t0 = time.time()
            rows = run_unit(ds, s)
            append_csv(OUT, rows)
            done = pd.read_csv(OUT)
            print(f'  {ds} seed{s}: {len(rows)} rows, {time.time() - t0:.0f}s', flush=True)
