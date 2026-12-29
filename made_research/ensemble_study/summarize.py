"""Summary of the ensemble-combiner study: mean test accuracy per combiner and paired comparison with the three references
(D1 = init axis, logit mean; MAD-E uniform = all 68, logit mean; MAD-E screened).  Pairs = (dataset, seed); p-values are NOMINAL (paired t-test and Wilcoxon),
Holm-corrected p over all combiners is given for the comparison with MAD-E screened.
    python -m made_research.ensemble_study.summarize [--csv path]"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REFS = {'D1': 'voting:logit_mean/init', 'MADE_uniform': 'voting:logit_mean/all', 'MADE_screened': 'voting:logit_mean/all_screened'}


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def main(csv, out, unit='seed'):
    d = pd.read_csv(csv)
    d['key'] = d.method + ':' + d.variant
    idx = ['dataset', 'seed'] + (['rep'] if unit == 'rep' else [])          # unit 'rep': GNN repeats of ONE LoRA run / split count as pairs (see the note printed below)
    piv = d.pivot_table(index=idx, columns='key', values='test')
    dsets = list(dict.fromkeys(piv.index.get_level_values(0)))
    rows = []
    for k in piv.columns:
        x = piv[k].dropna()
        r = dict(key=k, n_pairs=len(x), mean_test=x.mean())
        for ds_ in dsets:
            r[ds_] = piv.loc[ds_, k].mean()
        for rn, rk in REFS.items():
            if rk in piv.columns and k != rk:
                df = (piv[k] - piv[rk]).dropna()
                if len(df) >= 3 and df.std() > 0:
                    r[f'd_{rn}'] = df.mean()
                    r[f'wins_{rn}'] = f'{int((df > 0).sum())}/{len(df)}'
                    r[f'p_t_{rn}'] = stats.ttest_1samp(df, 0).pvalue
                    try:
                        r[f'p_w_{rn}'] = stats.wilcoxon(df).pvalue
                    except ValueError:
                        r[f'p_w_{rn}'] = np.nan
        rows.append(r)
    s = pd.DataFrame(rows).sort_values('mean_test', ascending=False)
    col = 'p_t_MADE_screened'
    if col in s:
        m = s[col].notna()
        s.loc[m, 'p_holm_MADE_screened'] = holm(s.loc[m, col].values)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    show = ['key', 'n_pairs', 'mean_test'] + dsets + ['d_D1', 'wins_D1', 'd_MADE_screened', 'wins_MADE_screened', 'p_t_MADE_screened', 'p_holm_MADE_screened']
    print(s[[c for c in show if c in s]].round(3).to_string(index=False))
    s.to_csv(out, index=False)
    print(f'\nsaved {out}\nNOTE: p-values nominal; learned combiners select every hyper-parameter by cross-validation inside the validation nodes; test is only reported.')
    moe = d[d.method == 'moe']
    if len(moe):
        print('\nMoE gate statistics (mean over runs):')
        for v, g in moe.groupby('variant'):
            ex = [pd.Series(eval_json(x)) for x in g.extra]
            if ex and 'effective_experts' in ex[0]:
                print(f"  {v}: effective experts {np.mean([e['effective_experts'] for e in ex]):.1f}, distinct top experts {np.mean([e['distinct_top_experts'] for e in ex]):.1f}, "
                      f"uncertain third: MoE {np.mean([e['acc_uncertain_third_moe'] for e in ex]):.2f} vs uniform {np.mean([e['acc_uncertain_third_uniform'] for e in ex]):.2f}")


def eval_json(x):
    import json
    return json.loads(x) if isinstance(x, str) else {}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.path.join(ROOT, 'made_research', 'results', 'ensemble_study.csv'))
    ap.add_argument('--unit', default='seed', choices=['seed', 'rep'])
    a = ap.parse_args()
    main(a.csv, a.csv.replace('.csv', '_summary.csv'), a.unit)
