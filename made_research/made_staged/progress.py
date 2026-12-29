"""How much of the staged MAD-E pipeline is done: exported members per (dataset, seed, rep) out of 68, and whether stage 2 (combine) has rows.
    python made_research\\made_staged\\progress.py [--combos cora:42,cora:43,...] [--reps 0]"""
import argparse
import os
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from made_research.made_staged import store  # noqa: E402

EXPECTED = {'init': 5, 'encoder': 25, 'view': 10, 'propagation': 10, 'input': 8, 'objective': 10}

ap = argparse.ArgumentParser()
ap.add_argument('--combos', default='cora:42,cora:43,cora:44,cora:45,citeseer:42,citeseer:43,citeseer:44,citeseer:45,pubmed:43,wikics:42')
ap.add_argument('--reps', default='0')
ap.add_argument('--llm', default='llama_3.2_1B')
ap.add_argument('--protocol', default='supervised')
a = ap.parse_args()
csv = os.path.join(ROOT, 'made_research', 'results', 'made_staged_results.csv')
res = pd.read_csv(csv) if os.path.exists(csv) else pd.DataFrame()
tot = done_n = 0
print('=' * 100)
print(f'{"dataset seed rep":22s} ' + ' '.join(f'{ax[:5]:>6s}' for ax in EXPECTED) + '   exported   combine')
print('-' * 100)
for c in a.combos.split(','):
    ds, seed = c.split(':')
    for rep in a.reps.split(','):
        run = os.path.join(ROOT, store.run_dir(ds, a.llm, a.protocol, int(seed), int(rep)))
        mem = store.list_members(run)
        cnt = {ax: len(mem.get(ax, [])) for ax in EXPECTED}
        n = sum(min(cnt[ax], EXPECTED[ax]) for ax in EXPECTED)
        comb = len(res[(res.dataset == ds) & (res.seed == int(seed)) & (res.rep == int(rep)) & (res.protocol == a.protocol)]) if len(res) else 0
        tot += 68
        done_n += n
        print(f'{ds + " " + seed + " " + rep:22s} ' + ' '.join(f'{cnt[ax]:>3d}/{EXPECTED[ax]:<2d}' for ax in EXPECTED) + f'   {n:>3d}/68    {"done (" + str(comb) + " rows)" if comb else "-"}')
print('-' * 100)
print(f'TOTAL members exported: {done_n}/{tot}  ({100 * done_n / tot:.1f}%)   remaining: {tot - done_n}')
print('=' * 100)
