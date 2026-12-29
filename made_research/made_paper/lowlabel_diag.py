"""Limited-label diagnostics for the MAD-E paper (reviewer follow-up), from the members cached by lowlabel_true.run_eval - nothing new is trained
when the caches exist (the four frozen-LLM GNNs are trained only if their cache is missing).

Questions:
  1. Is the collapse of the UNSCREENED ensembles (MAD-E uniform 65.9% on Cora at 2%, D1 uniform on PubMed at 5%) caused by members whose raw logits
     dominate the mean?  -> compare the mean of the logits with the mean of the softmax probabilities of the SAME members.
  2. Which members collapse, and why does the frozen-LLM reference become worse from 2% to 5% labels?  -> one row per member (val, test, logit norm).

Rows -> results/lowlabel_diag.csv   (dataset, seed, pct, pool, rule, val, test, n_kept, n_total)
        results/lowlabel_members.csv (dataset, seed, pct, pool, axis, name, val, test, logit_norm)

    python -m made_research.made_paper.lowlabel_diag [--datasets cora citeseer pubmed wikics] [--pcts 2 5]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from made.core import Spec, build_pool  # noqa: E402
from made_research import ideas as I  # noqa: E402
from made_research.library import _free, _path  # noqa: E402
from made_research.lowlabel_true.run_eval import LowTask, frozen_emb  # noqa: E402

RES = os.path.join(ROOT, 'made_research', 'results')
OUT, OUT_M = os.path.join(RES, 'lowlabel_diag.csv'), os.path.join(RES, 'lowlabel_members.csv')
FROZEN = ('SAGE', 'GCN', 'GAT', 'MLP')


def rules(t, L, key, rows, delta=5.0):
    """logit mean / probability mean, with and without screening, of the logits list L"""
    v = [I.score(t, l)['val'] for l in L]
    keep = [i for i, x in enumerate(v) if x >= max(v) - delta]
    P = [torch.softmax(l.float(), 1) for l in L]
    for rule, ens, n in (('logit mean', I.mean_logits(L), len(L)), ('prob mean', I.mean_logits(P), len(L)),
                         ('screened logit mean', I.mean_logits([L[i] for i in keep]), len(keep)), ('screened prob mean', I.mean_logits([P[i] for i in keep]), len(keep))):
        s = I.score(t, ens)
        rows.append(dict(**key, rule=rule, val=s['val'], test=s['test'], n_kept=n, n_total=len(L)))


def per_member(t, L, names, axes, key, rows):
    for l, nm, ax in zip(L, names, axes):
        s = I.score(t, l)
        rows.append(dict(**key, axis=ax, name=nm, val=s['val'], test=s['test'], logit_norm=l.float().norm(dim=1).mean().item()))


def run(ds, seed, pct):
    t = LowTask(ds, seed, pct)
    path = _path(t)
    if not os.path.exists(path):
        print(f'  {ds} p{pct} seed{seed}: no cached library ({path}) - skipped (run lowlabel_true.run_eval first)', flush=True)
        return [], []
    d = torch.load(path, weights_only=False, map_location='cpu')
    Lib = [l.to(t.y.device) for l in d['logits']]
    meta = d['meta']
    rows, mrows = [], []
    base = dict(dataset=ds, seed=seed, pct=pct)
    init = [i for i, m in enumerate(meta) if m['axis'] == 'init']
    rules(t, Lib, dict(base, pool='MAD-E'), rows)
    rules(t, [Lib[i] for i in init], dict(base, pool='D1'), rows)
    per_member(t, Lib, [m['name'] for m in meta], [m['axis'] for m in meta], dict(base, pool='MAD-E'), mrows)
    # frozen base LLM + four GNNs (the 'STAGE-like' reference of the paper), the same members as run_eval
    t.embs, t.inits, t._hp = {'frozen': frozen_emb(ds, t.llm)}, ['frozen'], {}
    Lf, _ = build_pool(t, [Spec('frozen', e, 'orig') for e in FROZEN], verbose=False)
    rules(t, Lf, dict(base, pool='frozen'), rows)
    per_member(t, Lf, [f'frozen/{e}' for e in FROZEN], ['frozen'] * len(FROZEN), dict(base, pool='frozen'), mrows)
    _free()
    return rows, mrows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed', 'wikics'])
    ap.add_argument('--pcts', nargs='+', type=int, default=[2, 5])
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    units = pd.read_csv(os.path.join(RES, 'lowlabel_true.csv'))[['dataset', 'seed', 'pct']].drop_duplicates()
    done = pd.read_csv(OUT) if os.path.exists(OUT) and not a.force else pd.DataFrame()
    done_m = pd.read_csv(OUT_M) if os.path.exists(OUT_M) and not a.force else pd.DataFrame()
    for u in units.itertuples():
        if u.dataset not in a.datasets or u.pct not in a.pcts:
            continue
        if len(done) and ((done.dataset == u.dataset) & (done.seed == u.seed) & (done.pct == u.pct)).any():
            continue
        r, m = run(u.dataset, int(u.seed), int(u.pct))
        if not r:
            continue
        done = pd.concat([done, pd.DataFrame(r)], ignore_index=True)
        done_m = pd.concat([done_m, pd.DataFrame(m)], ignore_index=True)
        done.to_csv(OUT, index=False)
        done_m.to_csv(OUT_M, index=False)
        x = pd.DataFrame(r).set_index(['pool', 'rule']).test
        print(f'  {u.dataset} p{u.pct} seed{u.seed}: MAD-E logits {x["MAD-E", "logit mean"]:.2f} probs {x["MAD-E", "prob mean"]:.2f} screened {x["MAD-E", "screened logit mean"]:.2f}'
              f' | frozen logits {x["frozen", "logit mean"]:.2f}', flush=True)
    if len(done):
        print('\nmean test accuracy (over seeds):')
        print(done.groupby(['pct', 'dataset', 'pool', 'rule']).test.mean().unstack('rule').round(2).to_string())
    if len(done_m):
        print('\nworst members per unit (test < 50%):')
        bad = done_m[done_m.test < 50]
        print(bad[['dataset', 'pct', 'seed', 'pool', 'name', 'val', 'test', 'logit_norm']].to_string(index=False) if len(bad) else '  none')
    print('done', flush=True)


if __name__ == '__main__':
    main()
