"""Axis-level greedy selection by VALIDATION accuracy (6 binary decisions instead of 68 member decisions).
Start from the init axis; repeatedly add the axis that raises validation accuracy of the uniform union most; stop when none helps.
Writes results/axis_select_<llm>.csv.  python -m made_research.run_axis_select [--llm ...]"""
import argparse, os
import numpy as np, pandas as pd
from scipy import stats
from made.core import Task
from made_research import ideas as I
from made_research.library import build_library

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
ORDER = ['init', 'encoder', 'view', 'propagation', 'input', 'objective']


def run_task(task):
    L, meta = build_library(task)
    ax = [m['axis'] for m in meta]
    idx = {k: [i for i, a in enumerate(ax) if a == k] for k in ORDER}
    sel, cur = ['init'], None
    def val_of(axes):
        return I.score(task, L[sum((idx[k] for k in axes), [])].mean(0))
    best = val_of(sel)
    while True:
        cand = [(val_of(sel + [k])['val'], k) for k in ORDER if k not in sel]
        if not cand: break
        v, k = max(cand)
        if v > best['val']:
            sel.append(k); best = val_of(sel)
        else: break
    return [dict(dataset=task.dataset, llm=task.llm, seed=task.seed, method='MAD-E (axis-greedy by val)', val=best['val'], test=best['test'], f1=best['f1'], cfg='+'.join(sel)),
            dict(dataset=task.dataset, llm=task.llm, seed=task.seed, method='MAD-E (all axes)', **{k: val_of(ORDER)[k] for k in ('val', 'test', 'f1')}, cfg='all'),
            dict(dataset=task.dataset, llm=task.llm, seed=task.seed, method='D1 uniform', **{k: val_of(['init'])[k] for k in ('val', 'test', 'f1')}, cfg='init')]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--llm', default='llama_3.2_1B'); a = ap.parse_args()
    rows = []
    for ds in ('cora', 'citeseer'):
        for s in (42, 43, 44, 45):
            rows += run_task(Task(ds, a.llm, s))
    d = pd.DataFrame(rows); d.to_csv(os.path.join(OUT, f'axis_select_{a.llm}.csv'), index=False)
    piv = d.pivot_table(index=['dataset', 'seed'], columns='method', values='test'); print(piv.mean().round(2))
    for m in ('MAD-E (axis-greedy by val)', 'MAD-E (all axes)'):
        x = piv[m] - piv['D1 uniform']; print(m, 'vs D1', round(x.mean(), 3), int((x > 0).sum()), '/8 p=%.4f' % stats.ttest_1samp(x, 0).pvalue)
    print(d[d.method.str.contains('greedy')][['dataset', 'seed', 'cfg']].to_string())
