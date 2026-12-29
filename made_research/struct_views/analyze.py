"""Summarise results/struct_views.csv: does diversity-based view selection beat random selection of the same size?
python -m made_research.struct_views.analyze  -> printed tables + results/struct_views_summary.csv
Unit = (dataset, seed); paired t-test over units, nominal p. All selections use validation / label-free disagreement only; test is read out."""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')


def paired(a, b):
    x = (a - b).dropna()
    if len(x) < 2:
        return np.nan, 0, len(x), np.nan
    return x.mean(), int((x > 0).sum()), len(x), (stats.ttest_1samp(x, 0).pvalue if x.std() > 0 else 1.0)


if __name__ == '__main__':
    path = os.path.join(R, 'struct_views.csv')
    if not os.path.exists(path):
        sys.exit('no results/struct_views.csv yet (run run_struct_views.bat)')
    d = pd.read_csv(path)
    units = d[['dataset', 'seed']].drop_duplicates().shape[0]
    print(f'units (dataset, seed): {units}')
    m = d[d.kind == 'member']
    print('\nquality of one member by view (mean test / val over inits, seeds, datasets):')
    print(m.groupby('view')[['test', 'val', 'n_edges']].mean().round(2).to_string())
    print('\nmember test accuracy by view and dataset:')
    print(m.pivot_table(index='view', columns='dataset', values='test').round(2).to_string())
    p = d[d.kind == 'pool']
    t = p.pivot_table(index=['dataset', 'seed'], columns='pool', values='test')
    dis = p.pivot_table(index=['dataset', 'seed'], columns='pool', values='disagreement_all')
    qual = p.pivot_table(index=['dataset', 'seed'], columns='pool', values='mean_member')
    print('\nmean test accuracy of each pool (over units):')
    print(t.mean().round(2).to_string())
    rows = []
    for k in sorted(p[p.pool.str.startswith('div-')].k.unique()):
        k = int(k)
        print(f'\n-- k = {k}')
        for a, b in ((f'div-{k}', f'random-{k}'), (f'div-{k}', f'accTop-{k}'), (f'div-{k}', f'accGreedy-{k}'), (f'accGreedy-{k}', f'random-{k}'), (f'accTop-{k}', f'random-{k}'), (f'div-{k}', 'D1'),
                     (f'random-{k}', 'D1')):
            mdif, w, n, pv = paired(t[a], t[b])
            rows.append(dict(k=k, a=a, b=b, mean_diff=mdif, wins=w, n_units=n, p=pv))
            print(f'   {a:14s} - {b:14s} {mdif:+.2f}  wins {w}/{n}  p={pv:.3f}')
        print(f'   label-free disagreement of the chosen members (all nodes, %): div {dis[f"div-{k}"].mean():.2f}  random {dis[f"random-{k}"].mean():.2f}  accTop {dis[f"accTop-{k}"].mean():.2f}'
              f'   mean member test acc: div {qual[f"div-{k}"].mean():.2f}  accTop {qual[f"accTop-{k}"].mean():.2f}')
    for a, b in (('all-screened', 'D1'), ('all-uniform', 'D1')):
        mdif, w, n, pv = paired(t[a], t[b])
        rows.append(dict(k=0, a=a, b=b, mean_diff=mdif, wins=w, n_units=n, p=pv))
        print(f'\n{a} - {b}: {mdif:+.2f}  wins {w}/{n}  p={pv:.3f}')
    pd.DataFrame(rows).to_csv(os.path.join(R, 'struct_views_summary.csv'), index=False)
    print('\nwritten results/struct_views_summary.csv')
