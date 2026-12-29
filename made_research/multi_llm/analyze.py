"""Summarise results/multi_llm.csv: 5-LLM ensembles (diversity from the backbone) versus DIVERGE-1 (diversity from the LoRA init).
python -m made_research.multi_llm.analyze            -> printed tables + results/multi_llm_summary.csv
Unit = (protocol, dataset, seed, rep); the LLMdiv value of a unit is the mean over the inits that all five LLMs share.
Paired t-test over units, nominal p (no multiple-test correction); selections never touch the test split (the screened / learnable rows select on validation)."""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
METHODS = ['uniform', 'screened', 'learnable', 'best_single_val']
KEY = ['proto', 'dataset', 'seed', 'rep']


def unit_table(d, method, col='test'):
    """one row per unit: D1 of llama, mean of the D1 of the other LLMs, LLMdiv (mean over inits), mixed"""
    p = d[(d.kind != 'member') & (d.method == method)]
    out = {}
    for k, g in p.groupby(KEY):
        r = {}
        r['D1 llama'] = g[g.pool == 'D1:llama_3.2_1B'][col].mean()
        oth = g[(g.kind == 'D1') & (g.pool != 'D1:llama_3.2_1B')]
        r['D1 other LLMs (mean)'] = oth[col].mean() if len(oth) else np.nan
        r['D1 best other LLM'] = oth[col].max() if len(oth) else np.nan
        r['LLMdiv'] = g[g.kind == 'LLMdiv'][col].mean() if (g.kind == 'LLMdiv').any() else np.nan
        r['mixed'] = g[g.pool == 'mixed'][col].mean()
        r['n_LLMdiv_inits'] = int((g.kind == 'LLMdiv').sum())
        out[k] = r
    return pd.DataFrame(out).T.rename_axis(KEY)


def paired(a, b):
    x = (a - b).dropna()
    if len(x) < 2:
        return np.nan, 0, len(x), np.nan
    return x.mean(), int((x > 0).sum()), len(x), (stats.ttest_1samp(x, 0).pvalue if x.std() > 0 else 1.0)


if __name__ == '__main__':
    path = os.path.join(R, 'multi_llm.csv')
    if not os.path.exists(path):
        sys.exit('no results/multi_llm.csv yet (run run_multi_llm_eval.bat)')
    d = pd.read_csv(path)
    rows = []
    for proto in sorted(d.proto.unique()):
        dp = d[d.proto == proto]
        print(f'\n===== protocol {proto}: {dp.groupby(["dataset"]).apply(lambda g: g[KEY[1:]].drop_duplicates().shape[0]).to_dict()} units per dataset =====')
        mem = dp[dp.kind == 'member']
        if len(mem):
            print('member accuracy (SAGE on one embedding), mean test over seeds and inits:')
            print(mem.pivot_table(index='llm', columns='dataset', values='test', aggfunc='mean').round(2).to_string())
        for method in METHODS:
            t = unit_table(dp, method)
            have = t['LLMdiv'].notna().sum()
            print(f'\n-- {proto} / {method}: units with a complete 5-LLM pool: {have} of {len(t)}')
            print(t.groupby('dataset')[['D1 llama', 'D1 other LLMs (mean)', 'D1 best other LLM', 'LLMdiv', 'mixed']].mean().round(2).to_string())
            for a, b, nm in (('LLMdiv', 'D1 llama', 'LLMdiv - D1(llama)'), ('LLMdiv', 'D1 other LLMs (mean)', 'LLMdiv - mean D1 of the other LLMs'), ('mixed', 'D1 llama', 'mixed - D1(llama)'),
                             ('mixed', 'LLMdiv', 'mixed - LLMdiv')):
                for scope, tt in (('all', t), *((ds, t.xs(ds, level='dataset', drop_level=False)) for ds in sorted(t.index.get_level_values('dataset').unique()))):
                    m, w, n, pv = paired(tt[a], tt[b])
                    rows.append(dict(proto=proto, method=method, scope=scope, comparison=nm, mean_diff=m, wins=w, n_units=n, p=pv))
                    if scope == 'all':
                        print(f'   {nm:38s} {m:+.2f}  wins {w}/{n}  p={pv:.3f}')
        # quality versus diversity: what drives the difference (uniform ensembles)
        u = dp[(dp.method == 'uniform') & (dp.kind != 'member')]
        print('\nquality and diversity of the uniform pools (mean over units):')
        print(u.groupby('kind')[['mean_member', 'oracle', 'disagreement', 'q_stat', 'test']].mean().round(2).to_string())
        print(u.groupby('pool')[['mean_member', 'disagreement', 'test']].mean().round(2).to_string())
    pd.DataFrame(rows).to_csv(os.path.join(R, 'multi_llm_summary.csv'), index=False)
    print('\nwritten results/multi_llm_summary.csv')
