"""Diversity regression, step 1: random sub-ensembles of the saved MAD-E members and their statistics (CPU only, no GPU, no training).

For every (dataset, seed) run, `--n_subsets` random subsets of the 68 members are drawn.  For every subset the file records
  quality   mean single-member accuracy                       (acc_mem_*)
  diversity mean pairwise disagreement D and mean pairwise Q   (D_*, Q_*)         -> definitions of eq. (dis) of the report, over the nodes of the side
  result    accuracy of the logit-mean ensemble of the subset   (ens_*)
  design    subset size, number of axes it covers, share of every axis
`*_val` is computed on the VALIDATION nodes (this is what the regression is fitted on), `*_test` on the TEST nodes (only used to confirm the fit).

Two sampling schemes, so that diversity is not tied to the composition of the library:
  random      size k ~ U{2..30}, members drawn uniformly from all 68
  axis_cover  c ~ U{1..6} axes are drawn, size k ~ U{2..min(30, #members of these axes)}, members drawn only from them

    python -m made_research.diversity_regression.sample [--datasets cora citeseer --seeds 42 43 44 45] [--n_subsets 2000]
Output: made_research/results/diversity_regression_subsets.csv   (resumable per (dataset, seed); --force recomputes)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from made_research.ensemble_study.base import Ctx  # noqa: E402  (maps torch.load to the CPU, chdir to ROOT)
from made_research.made_staged import store  # noqa: E402

OUT = os.path.join(ROOT, 'made_research', 'results', 'diversity_regression_subsets.csv')
MAX_K = 30


def pair_matrices(P, idx, y):
    """D [M,M] disagreement and Q [M,M] Yule's Q of the members' hard predictions on the nodes `idx`"""
    pred = P[:, idx].argmax(2)                                           # [M,T]
    corr = (pred == y[idx][None]).double()
    D = (pred[:, None, :] != pred[None, :, :]).double().mean(2)
    n11 = corr @ corr.T
    n00 = (1 - corr) @ (1 - corr).T
    n10 = corr @ (1 - corr).T
    n01 = n10.T
    den = n11 * n00 + n01 * n10
    Q = torch.where(den > 0, (n11 * n00 - n01 * n10) / den.clamp(min=1e-12), torch.ones_like(den))
    return D.numpy(), Q.numpy(), corr.mean(1).numpy() * 100


def draw(rng, scheme, ctx, keep=None):
    M, axes = ctx.M, ctx.axes
    keep = np.arange(M) if keep is None else keep
    if scheme == 'random':
        k = int(rng.integers(2, min(MAX_K, len(keep)) + 1))
        return np.sort(rng.choice(keep, size=k, replace=False))
    c = int(rng.integers(1, len(axes) + 1))
    pick = rng.choice(len(axes), size=c, replace=False)
    pool = np.array(sorted(i for a in pick for i in ctx.axis_index[axes[a]] if i in set(keep.tolist())))
    if len(pool) < 2:
        pool = keep
    k = int(rng.integers(2, min(MAX_K, len(pool)) + 1))
    return np.sort(rng.choice(pool, size=k, replace=False))


def run_one(dataset, seed, n_subsets, screen_margin=None):
    ctx = Ctx(dataset, seed)
    keep = None
    if screen_margin is not None:   # members within `screen_margin` validation points of the best member (validation only)
        mv = ctx.member_acc(ctx.idx_va)
        keep = (mv >= mv.max() - screen_margin).nonzero().squeeze(1).numpy()
    stats = {}
    for side, idx in (('val', ctx.idx_va), ('test', ctx.idx_te)):
        stats[side] = pair_matrices(ctx.P, idx, ctx.y) + (idx,)
    rng = np.random.default_rng(1000 * seed + sum(map(ord, dataset)))
    ax_of = np.array(ctx.ax_of)
    rows = []
    for scheme in ('random', 'axis_cover'):
        for _ in range(n_subsets // 2):
            sub = draw(rng, scheme, ctx, keep)
            k = len(sub)
            row = dict(dataset=dataset, seed=seed, scheme=scheme, k=k, n_axes=len(set(ax_of[sub])))
            for a in store.AXES:
                row[f'frac_{a}'] = float((ax_of[sub] == a).mean()) if a in ctx.axes else 0.0
            ens = ctx.L[sub].mean(0).argmax(1)
            for side, (D, Q, acc, idx) in stats.items():
                ix = np.ix_(sub, sub)
                row[f'acc_mem_{side}'] = float(acc[sub].mean())
                row[f'D_{side}'] = float(D[ix].sum() / (k * (k - 1))) * 100
                row[f'Q_{side}'] = float((Q[ix].sum() - k) / (k * (k - 1)))      # Q_mm = 1 on the diagonal
                row[f'ens_{side}'] = float((ens[idx] == ctx.y[idx]).float().mean()) * 100
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    ap.add_argument('--n_subsets', type=int, default=2000)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--out', default=OUT)
    ap.add_argument('--screen_margin', type=float, default=None, help='draw sub-ensembles only from members within this validation margin of the best one')
    a = ap.parse_args()
    OUT = a.out
    cur = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    todo = [(d, s) for d in a.datasets for s in a.seeds]
    for i, (d, s) in enumerate(todo, 1):
        if len(cur) and not a.force and ((cur.dataset == d) & (cur.seed == s)).any():
            print(f'[{i}/{len(todo)}] {d} seed {s}: already done', flush=True)
            continue
        if not os.path.isdir(store.run_dir(d, 'llama_3.2_1B', 'supervised', s, 0)):
            print(f'[{i}/{len(todo)}] {d} seed {s}: no saved members (run run_made_staged.bat first) - skipped', flush=True)
            continue
        df = run_one(d, s, a.n_subsets, a.screen_margin)
        if len(cur):
            cur = cur[~((cur.dataset == d) & (cur.seed == s))]
        cur = pd.concat([cur, df], ignore_index=True)
        os.makedirs(os.path.dirname(OUT), exist_ok=True)
        cur.to_csv(OUT, index=False)
        print(f'[{i}/{len(todo)}] {d} seed {s}: {len(df)} subsets  (mean ens val {df.ens_val.mean():.2f}, mean member val {df.acc_mem_val.mean():.2f})', flush=True)
