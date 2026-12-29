"""LLM axis: add members built on the embeddings of OTHER LLMs (same dataset, seed, split) to the library.
Pools (uniform logit mean) per task:  D1 of each LLM, D1 of the 3 LLMs (15), own 68-member library of each LLM,
union of the 3 libraries (204), own library + D1 of the other two LLMs.   -> results/llm_axis.csv
python -m made_research.run_llm_axis"""
import os
import pandas as pd
import torch
from made.core import Task
from made_research import ideas as I
from made_research.library import build_library

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
LLMS = ['llama_3.2_1B', 'gemma2_2B', 'smollm2_1.7B']
rows = []
for ds in ('cora', 'citeseer'):
    for s in (42, 43, 44, 45):
        T, lib, ax = {}, {}, {}
        for k in LLMS:
            T[k] = Task(ds, k, s)
            lib[k], meta = build_library(T[k]); ax[k] = [m['axis'] for m in meta]
        t0 = T[LLMS[0]]
        for k in LLMS[1:]:
            assert all(torch.equal(a, b) for a, b in zip(t0.masks, T[k].masks)) and torch.equal(t0.y, T[k].y), 'split differs'
        d1 = {k: lib[k][[i for i, a in enumerate(ax[k]) if a == 'init']] for k in LLMS}
        def rec(name, X):
            sc = I.score(t0, X.mean(0)); rows.append(dict(dataset=ds, seed=s, pool=name, n=X.shape[0], val=sc['val'], test=sc['test'], f1=sc['f1']))
        for k in LLMS:
            rec(f'D1 {k}', d1[k]); rec(f'library {k}', lib[k])
            rec(f'library {k} + D1 of other LLMs', torch.cat([lib[k]] + [d1[o] for o in LLMS if o != k]))
        rec('D1 of 3 LLMs', torch.cat([d1[k] for k in LLMS]))
        rec('union of 3 libraries', torch.cat([lib[k] for k in LLMS]))
        print(ds, s, flush=True)
pd.DataFrame(rows).to_csv(os.path.join(OUT, 'llm_axis.csv'), index=False)
