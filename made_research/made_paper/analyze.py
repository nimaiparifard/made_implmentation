"""MAD-E paper analyses on the SAVED member logits, for all four datasets (CPU only, no GPU, no training).

Every choice (greedy member selection, screening threshold) uses VALIDATION nodes only; test nodes are only reported.
All ensembles are the uniform logit mean of the chosen members (the MAD-E head).

  characterize  per axis: member accuracy, ensemble accuracy, oracle, disagreement D, Yule Q          -> made_paper_characterize.csv
  size_curve    accuracy vs library size N: D1 + (N-5) diverse members  vs  D1 + (N-5) homogeneous members  -> made_paper_size_curve.csv
  axis_control  D1 + axis  vs  D1 + same number of homogeneous members; library minus axis             -> made_paper_axis_control.csv
  compact       validation-based forward selection of K members vs random K and top-K by member accuracy  -> made_paper_compact.csv
  screening     sensitivity of the screened mean logit to the margin delta                              -> made_paper_screening.csv
  members       one row per member (val / test acc, F1, logit norm): single-model baseline              -> made_paper_members.csv
  (characterize / axis_control also split the encoder axis by architecture; axis_control and compact also give the screened versions)

Homogeneous members = SAGE members of the init axis trained with other GNN seeds (export_axis --rep 1..13 --axes init, written by run_made_finish.bat).
If fewer than needed exist, the homogeneous analyses use what is there and say so in the column `n_hom_pool`.

    python -m made_research.made_paper.analyze [--datasets cora citeseer pubmed wikics] [--seeds 42 43 44 45] [--only compact screening] [--force]
"""
import argparse
import os
import sys
import zlib

import numpy as np
import pandas as pd
import torch

from made_research.ensemble_study.base import Ctx, ROOT  # noqa: E402  (chdir ROOT, CPU torch.load)
from made_research.made_staged import store  # noqa: E402

RES = os.path.join(ROOT, 'made_research', 'results')
FILES = {k: os.path.join(RES, f'made_paper_{k}.csv') for k in ('characterize', 'size_curve', 'axis_control', 'compact', 'screening', 'members')}
LLM = 'llama_3.2_1B'
MAX_REPS = 13
SIZES = (5, 10, 20, 40, 68)
KS = (5, 10, 20, 30)
DELTAS = (0, 1, 2, 3, 5, 8, 10, 15, 20, 100)


# ------------------------------------------------------------------ small tensor helpers (logits X: [m,N,C])
def ens_acc(ctx, X, idx):
    return (X.mean(0)[idx].argmax(1) == ctx.y[idx]).float().mean().item() * 100


def mem_acc(ctx, X, idx):
    return (X[:, idx].argmax(2) == ctx.y[idx][None]).float().mean(1) * 100       # [m]


def group_stats(ctx, X, idx):
    """mean member accuracy, ensemble accuracy, oracle, mean pairwise disagreement (%), mean pairwise Yule Q"""
    P = X[:, idx].argmax(2)
    corr = (P == ctx.y[idx][None]).float()
    m = X.shape[0]
    out = dict(mean_member=corr.mean().item() * 100, ens=ens_acc(ctx, X, idx), oracle=corr.max(0).values.mean().item() * 100)
    if m > 1:
        iu = torch.triu_indices(m, m, 1)
        D = (P[:, None, :] != P[None, :, :]).float().mean(2)
        n11, n00 = corr @ corr.T, (1 - corr) @ (1 - corr).T
        n10 = corr @ (1 - corr).T
        n01 = n10.T
        den = n11 * n00 + n01 * n10
        Q = torch.where(den > 0, (n11 * n00 - n01 * n10) / den.clamp(min=1e-12), torch.ones_like(den))
        out.update(disagreement=D[iu[0], iu[1]].mean().item() * 100, q_stat=Q[iu[0], iu[1]].mean().item())
    return out


def val_ce(ctx, X):
    """validation cross-entropy of the mean-logit ensemble (tie-break only)"""
    lp = torch.log_softmax(X.mean(0)[ctx.idx_va], 1)
    return -lp[torch.arange(len(ctx.idx_va)), ctx.y[ctx.idx_va]].mean().item()


def load_homog(dataset, seed):
    """SAGE init-axis members of the repeats 1..MAX_REPS -> logits [H,N,C] (H = 5 per repeat) or None"""
    L = []
    for r in range(1, MAX_REPS + 1):
        run = store.run_dir(dataset, LLM, 'supervised', seed, r)
        try:
            _, X, _, _ = store.load_axes(run, axes=['init'])
        except FileNotFoundError:
            continue
        L.append(X.float())
    return torch.cat(L) if L else None


def rng_for(dataset, seed):
    return np.random.default_rng(1000 * seed + zlib.crc32(dataset.encode()) % 1000)


# ------------------------------------------------------------------ analyses
def encoder_groups(ctx):
    """Axis 2 split by architecture ('encoder:GCN', ...) and the four message-passing GNNs without the graph-free MLP (reviewer: is the weakness the MLP?)"""
    out = {}
    for i in ctx.axis_index.get('encoder', []):
        arch = ctx.names[i].split('/', 1)[1].rsplit('_', 1)[0]          # 'encoder/TransformerConv_pissa' -> 'TransformerConv'
        out.setdefault(f'encoder:{arch}', []).append(i)
    gnn = [i for k, ix in out.items() if k != 'encoder:MLP' for i in ix]
    if gnn:
        out['encoder (GNNs, no MLP)'] = sorted(gnn)
    return out


def characterize(ctx, hom, rows, **_):
    pools = [('init (D1)', ctx.axis_index['init'])] + [(a, ctx.axis_index[a]) for a in ctx.axes if a != 'init'] + [('all axes', list(range(ctx.M)))]
    pools += list(encoder_groups(ctx).items())
    for name, ix in pools:
        X = ctx.L[ix]
        te, va = group_stats(ctx, X, ctx.idx_te), group_stats(ctx, X, ctx.idx_va)
        rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, pool=name, n=len(ix), mean_member_test=te['mean_member'], ens_test=te['ens'], oracle_test=te['oracle'],
                         disagreement_test=te.get('disagreement'), q_test=te.get('q_stat'), ens_val=va['ens'], disagreement_val=va.get('disagreement')))
    if hom is not None:
        X = hom[:63]
        te = group_stats(ctx, X, ctx.idx_te)
        rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, pool='homogeneous (SAGE, other GNN seeds)', n=X.shape[0], mean_member_test=te['mean_member'],
                         ens_test=te['ens'], oracle_test=te['oracle'], disagreement_test=te.get('disagreement'), q_test=te.get('q_stat'),
                         ens_val=ens_acc(ctx, X, ctx.idx_va)))


def size_curve(ctx, hom, rows, draws, **_):
    init = ctx.axis_index['init']
    rest = [i for i in range(ctx.M) if i not in init]
    rng = rng_for(ctx.dataset, ctx.seed)
    D1 = ctx.L[init]
    for N in SIZES:
        k = N - len(init)
        kinds = [('diverse', ctx.L[rest], len(rest))]
        if hom is not None:
            kinds.append(('homogeneous', hom, hom.shape[0]))
        for kind, pool, npool in kinds:
            kk = min(k, npool)
            nd = 1 if kk == npool else draws
            te, va = [], []
            for _ in range(nd):
                pick = rng.choice(npool, size=kk, replace=False) if kk < npool else np.arange(npool)
                X = torch.cat([D1, pool[pick]]) if kk else D1
                te.append(ens_acc(ctx, X, ctx.idx_te))
                va.append(ens_acc(ctx, X, ctx.idx_va))
            rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, N=len(init) + kk, N_requested=N, kind=kind, draws=nd, test=float(np.mean(te)), test_std=float(np.std(te)),
                             val=float(np.mean(va)), n_hom_pool=0 if hom is None else hom.shape[0]))


def axis_control(ctx, hom, rows, draws, **_):
    init = ctx.axis_index['init']
    D1 = ctx.L[init]
    rng = rng_for(ctx.dataset, ctx.seed + 7)

    def rec(pool, kind, X, axis='', nd=1, sd=0.0, te=None):
        rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, pool=pool, kind=kind, axis=axis, n=X.shape[0], test=ens_acc(ctx, X, ctx.idx_te) if te is None else te,
                         test_std=sd, val=ens_acc(ctx, X, ctx.idx_va), draws=nd))

    # the MAD-E head screens the members (margin 5 on validation accuracy); the controls get the same screening so that the comparison is fair
    def screened(X, delta=5.0):
        mv = mem_acc(ctx, X, ctx.idx_va)
        return X[(mv >= mv.max() - delta).nonzero().squeeze(1)]

    rec('D1', 'base', D1)
    for a in ctx.axes:
        if a == 'init':
            continue
        ix = ctx.axis_index[a]
        n = len(ix)
        rest = ctx.L[[i for i in range(ctx.M) if i not in ix]]
        rec(f'{a} alone', 'alone', ctx.L[ix], a)
        rec(f'D1 + {a}', 'plus', torch.cat([D1, ctx.L[ix]]), a)
        rec(f'library minus {a}', 'minus', rest, a)
        # the same three quantities for the deployed (screened) head
        rec(f'D1 + {a} (screened)', 'plus_screened', screened(torch.cat([D1, ctx.L[ix]])), a)
        rec(f'library minus {a} (screened)', 'minus_screened', screened(rest), a)
        if hom is not None and hom.shape[0] >= n:
            picks = [rng.choice(hom.shape[0], size=n, replace=False) for _ in range(draws)]
            t = [ens_acc(ctx, torch.cat([D1, hom[p]]), ctx.idx_te) for p in picks]
            rec(f'D1 + {n} homogeneous', 'plus_ctrl', torch.cat([D1, hom[:n]]), a, draws, float(np.std(t)), float(np.mean(t)))
            ts = [ens_acc(ctx, screened(torch.cat([D1, hom[p]])), ctx.idx_te) for p in picks]
            rec(f'D1 + {n} homogeneous (screened)', 'plus_ctrl_screened', screened(torch.cat([D1, hom[:n]])), a, draws, float(np.std(ts)), float(np.mean(ts)))
    for g, ix in encoder_groups(ctx).items():                         # D1 + one encoder architecture (or the four GNNs without the MLP)
        rec(f'D1 + {g}', 'plus_sub', torch.cat([D1, ctx.L[ix]]), g)
        rec(f'D1 + {g} (screened)', 'plus_sub_screened', screened(torch.cat([D1, ctx.L[ix]])), g)
    rec('library (all axes)', 'lib', ctx.L)
    if hom is not None:
        m = min(63, hom.shape[0])
        rec(f'D1 + {m} homogeneous', 'lib_ctrl', torch.cat([D1, hom[:m]]))

    rec('D1 (screened)', 'base_screened', screened(D1))
    rec('library (screened)', 'lib_screened', screened(ctx.L))
    if hom is not None:
        m = min(63, hom.shape[0])
        rec(f'D1 + {m} homogeneous (screened)', 'lib_ctrl_screened', screened(torch.cat([D1, hom[:m]])))


def compact(ctx, hom, rows, draws, **_):
    M = ctx.M
    ax = np.array(ctx.ax_of)
    ma_val = mem_acc(ctx, ctx.L, ctx.idx_va)
    order = []
    chosen = []
    cur = None
    for _ in range(max(KS)):
        best, bkey = None, None
        for i in range(M):
            if i in chosen:
                continue
            X = ctx.L[chosen + [i]]
            key = (ens_acc(ctx, X, ctx.idx_va), -val_ce(ctx, X))
            if bkey is None or key > bkey:
                best, bkey = i, key
        chosen.append(best)
        order.append(best)
    rng = rng_for(ctx.dataset, ctx.seed + 13)
    top = torch.argsort(ma_val, descending=True).tolist()
    for K in KS:
        sel = order[:K]
        X = ctx.L[sel]
        comp = {a: int((ax[sel] == a).sum()) for a in ctx.axes}
        rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, K=K, method='forward selection (validation)', draws=1, test=ens_acc(ctx, X, ctx.idx_te), test_std=0.0,
                         val=ens_acc(ctx, X, ctx.idx_va), n_axes=int(sum(v > 0 for v in comp.values())), composition=str(comp)))
        Xt = ctx.L[top[:K]]
        rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, K=K, method='top-K by member validation accuracy', draws=1, test=ens_acc(ctx, Xt, ctx.idx_te), test_std=0.0,
                         val=ens_acc(ctx, Xt, ctx.idx_va), n_axes=int(len(set(ax[top[:K]]))), composition=''))
        t, v = [], []
        for _ in range(draws):
            pick = rng.choice(M, size=K, replace=False)
            t.append(ens_acc(ctx, ctx.L[pick], ctx.idx_te))
            v.append(ens_acc(ctx, ctx.L[pick], ctx.idx_va))
        rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, K=K, method='random K', draws=draws, test=float(np.mean(t)), test_std=float(np.std(t)), val=float(np.mean(v)),
                         n_axes=None, composition=''))
    # random K drawn only from the members kept by the screening (delta = 5): does forward selection add anything beyond the threshold?
    rng_s = rng_for(ctx.dataset, ctx.seed + 17)                      # own generator, so the draws above are unchanged
    kept = (ma_val >= ma_val.max() - 5.0).nonzero().squeeze(1).tolist()
    for K in KS:
        kk = min(K, len(kept))
        t, v = [], []
        for _ in range(draws if kk < len(kept) else 1):
            pick = [kept[j] for j in rng_s.choice(len(kept), size=kk, replace=False)]
            t.append(ens_acc(ctx, ctx.L[pick], ctx.idx_te))
            v.append(ens_acc(ctx, ctx.L[pick], ctx.idx_va))
        rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, K=K, method='random K (screened pool)', draws=len(t), test=float(np.mean(t)), test_std=float(np.std(t)),
                         val=float(np.mean(v)), n_axes=None, composition=f'pool={len(kept)}'))
    rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, K=len(kept), method='all members (screened)', draws=1, test=ens_acc(ctx, ctx.L[kept], ctx.idx_te), test_std=0.0,
                     val=ens_acc(ctx, ctx.L[kept], ctx.idx_va), n_axes=int(len(set(ax[kept]))), composition=''))
    init = ctx.axis_index['init']
    mi = mem_acc(ctx, ctx.L[init], ctx.idx_va)
    ki = [init[j] for j in (mi >= mi.max() - 5.0).nonzero().squeeze(1).tolist()]
    rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, K=len(ki), method='D1 (init axis, screened)', draws=1, test=ens_acc(ctx, ctx.L[ki], ctx.idx_te), test_std=0.0,
                     val=ens_acc(ctx, ctx.L[ki], ctx.idx_va), n_axes=1, composition=''))
    rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, K=len(init), method='D1 (init axis)', draws=1, test=ens_acc(ctx, ctx.L[init], ctx.idx_te), test_std=0.0,
                     val=ens_acc(ctx, ctx.L[init], ctx.idx_va), n_axes=1, composition=''))
    rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, K=M, method='all members', draws=1, test=ens_acc(ctx, ctx.L, ctx.idx_te), test_std=0.0,
                     val=ens_acc(ctx, ctx.L, ctx.idx_va), n_axes=len(ctx.axes), composition=''))


def screening(ctx, hom, rows, **_):
    for pool, ix in (('library', list(range(ctx.M))), ('init (D1)', ctx.axis_index['init'])):
        X = ctx.L[ix]
        mv = mem_acc(ctx, X, ctx.idx_va)
        for d in DELTAS:
            keep = (mv >= mv.max() - d).nonzero().squeeze(1)
            Xk = X[keep]
            rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, pool=pool, delta=d, n_total=len(ix), n_kept=len(keep), test=ens_acc(ctx, Xk, ctx.idx_te),
                             val=ens_acc(ctx, Xk, ctx.idx_va)))


def members(ctx, hom, rows, **_):
    """one row per member: validation / test accuracy, test Macro-F1, mean logit norm (single-model baseline, per-architecture view, scale check)"""
    from sklearn.metrics import f1_score
    va, te = mem_acc(ctx, ctx.L, ctx.idx_va), mem_acc(ctx, ctx.L, ctx.idx_te)
    y = ctx.y[ctx.idx_te].numpy()
    for i, name in enumerate(ctx.names):
        p = ctx.L[i, ctx.idx_te].argmax(1).numpy()
        rows.append(dict(dataset=ctx.dataset, seed=ctx.seed, axis=ctx.ax_of[i], name=name, val=va[i].item(), test=te[i].item(),
                         f1=float(f1_score(y, p, average='macro')) * 100, logit_norm=ctx.L[i].norm(dim=1).mean().item(),
                         kept_delta5=bool(va[i] >= va.max() - 5.0)))


ANALYSES = dict(characterize=characterize, size_curve=size_curve, axis_control=axis_control, compact=compact, screening=screening, members=members)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed', 'wikics'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    ap.add_argument('--only', nargs='+', default=list(ANALYSES), choices=list(ANALYSES))
    ap.add_argument('--draws', type=int, default=20, help='random subsets per size / control')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    done = {k: (pd.read_csv(FILES[k]) if os.path.exists(FILES[k]) and not a.force else pd.DataFrame()) for k in a.only}
    for ds in a.datasets:
        for s in a.seeds:
            todo = [k for k in a.only if not (len(done[k]) and ((done[k].dataset == ds) & (done[k].seed == s)).any())]
            if not todo:
                print(f'{ds} {s}: all analyses already done', flush=True)
                continue
            try:
                ctx = Ctx(ds, s)
            except FileNotFoundError as e:
                print(f'{ds} {s}: SKIPPED - no exported members yet ({e})', flush=True)
                continue
            hom = load_homog(ds, s)
            print(f'{ds} {s}: {ctx.M} members, homogeneous pool {0 if hom is None else hom.shape[0]}, analyses {todo}', flush=True)
            for k in todo:
                rows = []
                ANALYSES[k](ctx, hom, rows, draws=a.draws)
                done[k] = pd.concat([done[k], pd.DataFrame(rows)], ignore_index=True)
                done[k].to_csv(FILES[k], index=False)
    print('done', flush=True)


if __name__ == '__main__':
    main()
