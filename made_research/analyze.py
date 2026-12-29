"""Aggregate ideas_all_<llm>.csv -> paired comparison against DIVERGE-1 (val-selected configs only).

python -m made_research.analyze [--llm llama_3.2_1B]
Writes results/ideas_summary_<llm>.csv and prints the table.
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def selected(d):
    return d[d.config.str.endswith(' *') | d.idea.isin(['D1', 'I8 Caruana selection', 'I9 big pool uniform'])]


def summarize(llm):
    d = selected(pd.read_csv(os.path.join(HERE, f'ideas_all_{llm}.csv')))
    key = ['dataset', 'seed']
    base = d[d.idea == 'D1'].set_index(key)
    rows = []
    for idea, g in d[d.idea != 'D1'].groupby('idea'):
        g = g.set_index(key)
        for col, bcol, name in (('test', 'test', 'uniform'), ('learnable_test', 'learnable_test', 'learnable')):
            if g[col].isna().all():
                continue
            a, b = g[col].dropna(), base[bcol].reindex(g[col].dropna().index)
            diff = a - b
            rows.append(dict(idea=idea, head=name, n=len(diff), cora=diff[diff.index.get_level_values(0) == 'cora'].mean(),
                             citeseer=diff[diff.index.get_level_values(0) == 'citeseer'].mean(), mean=diff.mean(), sd=diff.std(),
                             wins=int((diff > 0).sum()), ties=int((diff == 0).sum()),
                             p_t=stats.ttest_1samp(diff, 0).pvalue if diff.std() > 0 else 1.0,
                             p_w=stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0,
                             test=a.mean(), base=b.mean()))
    out = pd.DataFrame(rows)
    out['p_holm'] = np.nan
    for head in out['head'].unique():
        m = out['head'] == head
        out.loc[m, 'p_holm'] = holm(out.loc[m, 'p_t'])
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', default='llama_3.2_1B')
    a = ap.parse_args()
    o = summarize(a.llm)
    o.to_csv(os.path.join(HERE, f'ideas_summary_{a.llm}.csv'), index=False)
    pd.set_option('display.width', 220)
    print(o.round(3).to_string())
