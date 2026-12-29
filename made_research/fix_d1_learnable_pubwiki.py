"""Recompute 'D1 learnable' for PubMed / WikiCS in results/more_datasets.csv with the CORRECT split seed (see run_more_datasets.head).
The old values (made with a different random split than the LoRA fine-tuning split) are kept in results/more_datasets_before_fix.csv.
    python -u -m made_research.fix_d1_learnable_pubwiki"""
import os
import shutil

import pandas as pd

from made.core import build_pool, pool_diverge1
from made_research.run_more_datasets import OUT, RepTask, head

path = os.path.join(OUT, 'more_datasets.csv')
bak = os.path.join(OUT, 'more_datasets_before_fix.csv')
if not os.path.exists(bak):
    shutil.copy(path, bak)
d = pd.read_csv(path)
for (ds, s, r), g in d[d.dataset.isin(['pubmed', 'wikics'])].groupby(['dataset', 'split_seed', 'rep']):
    t = RepTask(ds, 'llama_3.2_1B', int(s), int(r))
    L1, _ = build_pool(t, pool_diverge1(t.inits), verbose=False)
    e = head(t, L1, 'learnable')
    m = (d.dataset == ds) & (d.split_seed == s) & (d.rep == r) & (d.method == 'D1 learnable')
    old = d.loc[m, 'test'].values
    d.loc[m, ['val', 'test', 'f1']] = [e['val'], e['test'], e['f1']]
    print(f'{ds} seed{s} rep{r}: D1 learnable test {old} -> {e["test"]:.2f}', flush=True)
d.to_csv(path, index=False)
x = d[d.dataset.isin(['pubmed', 'wikics'])].pivot_table(index=['dataset', 'rep'], columns='method', values='test')
print((x['D1 learnable'] - x['D1 uniform']).groupby('dataset').mean().round(2))
