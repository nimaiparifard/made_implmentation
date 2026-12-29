"""Cheap post-hoc analysis on the SAVED logits (no training): which small combinations of axes keep the gain of the full 68-member MAD-E?
Uniform / uniform_screened only (learnable is expensive).  Rows -> printed table.    python -m made_research.made_staged.lean_subsets"""
import itertools
import os

import numpy as np
import pandas as pd
import torch
from scipy import stats

from made_research.made_staged import store
from made_research.made_staged.combine import Targets, score, screen

COMBOS = [('cora', s) for s in (42, 43, 44, 45)] + [('citeseer', s) for s in (42, 43, 44, 45)] + [('pubmed', 43), ('wikics', 42)]
SUBSETS = {'init (D1)': ['init'], 'init+view': ['init', 'view'], 'init+view+objective': ['init', 'view', 'objective'], 'init+view+input': ['init', 'view', 'input'],
           'all minus encoder': ['init', 'view', 'propagation', 'input', 'objective'], 'all (68)': store.AXES}
rows = []
for ds, seed in COMBOS:
    run = store.run_dir(ds, 'llama_3.2_1B', 'supervised', seed, 0)
    names, L, _, ax_of = store.load_axes(run, device='cuda:0' if torch.cuda.is_available() else 'cpu')
    T = Targets(ds, 'llama_3.2_1B', seed, 'supervised')
    for nm, axs in SUBSETS.items():
        Ls = [L[i] for i, a in enumerate(ax_of) if a in axs]
        rows.append(dict(dataset=ds, seed=seed, subset=nm, n=len(Ls), uniform=score(T, torch.stack(Ls).mean(0))['test'],
                         screened=score(T, torch.stack(screen(T, Ls, 5.0)).mean(0))['test']))
d = pd.DataFrame(rows)
print('mean test accuracy over seeds (uniform / screened) and members')
t = d.groupby(['subset', 'dataset']).agg(u=('uniform', 'mean'), s=('screened', 'mean'), n=('n', 'first')).round(2).unstack('dataset')
print(t.to_string())
cs = d[d.dataset.isin(['cora', 'citeseer'])].pivot_table(index=['dataset', 'seed'], columns='subset', values='screened')
print('\nCora+CiteSeer (8 pairs), screened, difference to init (D1):')
for nm in SUBSETS:
    if nm.startswith('init (D1)'):
        continue
    x = cs[nm] - cs['init (D1)']
    print(f'  {nm:22s} {x.mean():+.2f}  wins {int((x > 0).sum())}/8  p={stats.ttest_1samp(x, 0).pvalue:.3f}')
d.to_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'made_staged_lean.csv'), index=False)
print('saved results/made_staged_lean.csv')
