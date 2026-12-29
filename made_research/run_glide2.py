"""GLIDE variants on axis-GROUPS: members are first averaged inside their diversity axis (init/encoder/view/propagation/input/objective),
so the 25-member encoder axis cannot dominate and competence is estimated for 6 groups instead of 68 members (less noise).
Writes results/glide2_<llm>.csv.  python -m made_research.run_glide2 [--llm ...]"""
import argparse, os
import pandas as pd, torch
from made.core import Task
from made_research import ideas as I
from made_research.glide import Glide
from made_research.library import build_library

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
ORDER = ['init', 'encoder', 'view', 'propagation', 'input', 'objective']


def run_task(task):
    L, meta = build_library(task)
    ax = [m['axis'] for m in meta]
    G = torch.stack([L[[i for i, a in enumerate(ax) if a == k]].mean(0) for k in ORDER])      # [6,N,C]
    rows = []
    def add(m, sc, cfg=''):
        rows.append(dict(dataset=task.dataset, llm=task.llm, seed=task.seed, method=m, val=sc['val'], test=sc['test'], f1=sc['f1'], cfg=cfg))
    add('library uniform', I.score(task, L.mean(0)))
    add('axis-balanced uniform', I.score(task, G.mean(0)))
    for name, lams in (('GLIDE-axis (graph+feature)', (0.0, 0.5, 1.0)), ('GLIDE-axis graph-only', (1.0,)), ('GLIDE-axis feature-only', (0.0,))):
        g = Glide(task, G)
        grid = g.grid(lams=lams, modes=(('topk', 2), ('topk', 3), ('topk', 4), ('soft', 10), ('soft', 30)))
        b = max(grid, key=lambda r: r['val'])
        add(name, b, f"a={b['alpha']},lam={b['lam']},kappa={b['kappa']},{b['mode']}{b['par']}")
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--llm', default='llama_3.2_1B'); a = ap.parse_args()
    rows = []
    for ds in ('cora', 'citeseer'):
        for s in (42, 43, 44, 45):
            rows += run_task(Task(ds, a.llm, s))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'glide2_{a.llm}.csv'), index=False)
    piv = pd.DataFrame(rows).pivot_table(index=['dataset', 'seed'], columns='method', values='test')
    print(piv.mean().round(2))
    import numpy as np
    from scipy import stats
    for m in piv.columns:
        if m != 'library uniform':
            d = piv[m] - piv['library uniform']; print(m, 'vs library uniform', round(d.mean(), 3), int((d > 0).sum()), '/8 p=%.3f' % stats.ttest_1samp(d, 0).pvalue)
