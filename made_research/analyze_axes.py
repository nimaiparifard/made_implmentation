"""Paired tests for the axis analysis. python -m made_research.analyze_axes [--llm ...]"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats
from made_research.analyze import holm
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
AXES = ['encoder', 'view', 'propagation', 'input', 'objective']


def pair(piv, a, b):
    d = (piv[a] - piv[b]).dropna()
    return dict(a=a, b=b, mean=d.mean(), wins=int((d > 0).sum()), n=len(d), p=stats.ttest_1samp(d, 0).pvalue)


def summarize(llm):
    d = pd.read_csv(os.path.join(HERE, f'axes_{llm}.csv'))
    piv = d.pivot_table(index=['dataset', 'seed'], columns='pool', values='test')
    desc = d.groupby('pool')[['n', 'test', 'mean_member', 'oracle', 'disagreement', 'q_stat']].mean()
    rows = [dict(kind='library vs size-matched homogeneous', **pair(piv, 'library (all axes)', 'D1 + 63 homogeneous')),
            dict(kind='library vs D1', **pair(piv, 'library (all axes)', 'D1')),
            dict(kind='size-matched homogeneous vs D1', **pair(piv, 'D1 + 63 homogeneous', 'D1'))]
    for a in AXES:
        n = int(desc.loc[f'D1 + {a}', 'n'] - 5)
        rows.append(dict(kind=f'D1+{a} vs D1+{n} homogeneous (axis effect, size-controlled)', **pair(piv, f'D1 + {a}', f'D1 + {n} homogeneous')))
        rows.append(dict(kind=f'library minus {a} vs library (drop one axis)', **pair(piv, f'library minus {a}', 'library (all axes)')))
        rows.append(dict(kind=f'{a} alone vs D1', **pair(piv, f'{a} alone', 'D1')))
    o = pd.DataFrame(rows)
    o['p_holm'] = holm(o.p)
    return o, desc


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--llm', default='llama_3.2_1B'); a = ap.parse_args()
    o, desc = summarize(a.llm)
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 80)
    print(desc.round(2).to_string()); print(o.drop(columns=['a', 'b']).round(3).to_string())
    o.to_csv(os.path.join(HERE, f'axes_summary_{a.llm}.csv'), index=False)
