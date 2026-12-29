"""Where does diversity come from?  Axis analysis on the cached library with size-matched homogeneous controls.

For every task: uniform ensembles of
  D1                      (init axis, 5 SAGE)
  <axis> alone            (members of one axis only)
  D1 + <axis>             vs   D1 + n homogeneous SAGE seeds (same n)       <- size control
  library minus <axis>    vs   library                                         <- leave-one-axis-out
  library vs D1 + 63 homogeneous SAGE seeds (same total size)
Writes results/axes_<llm>.csv.   python -m made_research.run_axes [--llm ...]
"""
import argparse
import os

import pandas as pd
import torch

from made.core import Spec, Task, build_pool, diversity_stats
from made_research import ideas as I
from made_research.library import build_library

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
AXES = ['encoder', 'view', 'propagation', 'input', 'objective']


def run_task(task):
    L, meta = build_library(task)
    ax = [m['axis'] for m in meta]
    ix = lambda axes: [i for i, a in enumerate(ax) if a in axes]
    specs = [Spec(i, 'SAGE', 'orig', gseed=g) for g in range(1, 14) for i in task.inits]
    H, _ = build_pool(task, specs, verbose=False)
    H = torch.stack(H)[:63]
    D1 = L[ix({'init'})]
    rows = []

    def rec(name, kind, X, axis='', n_ref=None):
        sc = I.score(task, X.mean(0))
        dv = diversity_stats(task, list(X)) if X.shape[0] > 1 else {}
        rows.append(dict(dataset=task.dataset, llm=task.llm, seed=task.seed, pool=name, kind=kind, axis=axis, n=X.shape[0], val=sc['val'],
                         test=sc['test'], mean_member=dv.get('mean_member'), oracle=dv.get('oracle'), disagreement=dv.get('disagreement'),
                         q_stat=dv.get('q_stat')))

    rec('D1', 'base', D1)
    for a in AXES:
        n = len(ix({a}))
        rec(f'{a} alone', 'alone', L[ix({a})], a)
        rec(f'D1 + {a}', 'plus', torch.cat([D1, L[ix({a})]]), a)
        rec(f'D1 + {n} homogeneous', 'plus_ctrl', torch.cat([D1, H[:n]]), a)
        rec(f'library minus {a}', 'minus', L[ix(set(ax) - {a})], a)
    rec('library (all axes)', 'lib', L)
    rec('D1 + 63 homogeneous', 'lib_ctrl', torch.cat([D1, H]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', default='llama_3.2_1B')
    a = ap.parse_args()
    rows = []
    for ds in ('cora', 'citeseer'):
        for s in (42, 43, 44, 45):
            rows += run_task(Task(ds, a.llm, s))
            print(ds, s, flush=True)
            pd.DataFrame(rows).to_csv(os.path.join(OUT, f'axes_{a.llm}.csv'), index=False)


if __name__ == '__main__':
    main()
