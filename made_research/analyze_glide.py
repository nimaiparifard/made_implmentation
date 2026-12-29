"""Paired comparison of every method against D1 uniform / D1 learnable (Holm over methods). python -m made_research.analyze_glide [--llm ...]"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats
from made_research.analyze import holm

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def summarize(llm):
    d = pd.read_csv(os.path.join(HERE, f'glide_{llm}.csv'))
    d['method'] = d.method.str.replace(r'library uniform \(\d+\)', 'library uniform', regex=True)
    piv = d.pivot_table(index=['dataset', 'seed'], columns='method', values='test')
    rows = []
    for m in piv.columns:
        if m in ('D1 uniform', 'oracle (any member right)'):
            continue
        for ref in ('D1 uniform', 'D1 learnable'):
            if m == ref:
                continue
            diff = (piv[m] - piv[ref]).dropna()
            ds = diff.index.get_level_values(0)
            rows.append(dict(method=m, ref=ref, test=piv[m].mean(), cora=diff[ds == 'cora'].mean(), citeseer=diff[ds == 'citeseer'].mean(),
                             mean=diff.mean(), sd=diff.std(), wins=int((diff > 0).sum()), n=len(diff),
                             p_t=stats.ttest_1samp(diff, 0).pvalue, p_w=stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0))
    o = pd.DataFrame(rows)
    o['p_holm'] = np.nan
    for ref in o.ref.unique():
        m = o.ref == ref
        o.loc[m, 'p_holm'] = holm(o.loc[m, 'p_t'])
    base = piv[['D1 uniform', 'D1 learnable']].mean()
    orc = piv['oracle (any member right)'].mean()
    return o, base, orc


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--llm', default='llama_3.2_1B'); a = ap.parse_args()
    o, base, orc = summarize(a.llm)
    pd.set_option('display.width', 220)
    print(base.round(2).to_dict(), 'oracle', round(orc, 2)); print(o.round(3).to_string())
    o.to_csv(os.path.join(HERE, f'glide_summary_{a.llm}.csv'), index=False)
