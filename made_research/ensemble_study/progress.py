"""How many (dataset, seed) runs of every combiner module are finished (8 expected for Cora+CiteSeer x seeds 42-45).
    python -m made_research.ensemble_study.progress"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CSV = os.environ.get('ENSEMBLE_STUDY_CSV', os.path.join(ROOT, 'made_research', 'results', 'ensemble_study.csv'))
EXPECT = {'voting': 14, 'weighted': 3, 'stacking': 4, 'bagging': 3, 'boosting': 2, 'moe': 2}      # variants per (dataset, seed)
PAIRS = int(os.environ.get('ES_UNITS', 8))
d = pd.read_csv(CSV) if os.path.exists(CSV) else pd.DataFrame(columns=['dataset', 'seed', 'method', 'variant'])
print('=' * 78)
print(f'{"module":10s} {"done":>8s}   progress')
print('-' * 78)
td = tn = 0
for m, nv in EXPECT.items():
    n = len(d[d.method == m].drop_duplicates(['dataset', 'seed', 'rep', 'variant'] if 'rep' in d else ['dataset', 'seed', 'variant']))
    tot = nv * PAIRS
    n = min(n, tot)
    bar = '#' * int(20 * n / tot) + '.' * (20 - int(20 * n / tot))
    print(f'{m:10s} {n:>4d}/{tot:<4d}  [{bar}] {100 * n / tot:5.1f}%')
    td += n
    tn += tot
print('-' * 78)
print(f'{"TOTAL":10s} {td:>4d}/{tn:<4d}  {100 * td / tn:5.1f}%')
print('=' * 78)
