"""MAD-E with the LEARNABLE head (the biggest open question: on PubMed / WikiCS the learnable head of DIVERGE-1 was far better than uniform averaging).
Same tasks / members / splits as run_more_datasets.py (supervised 60/20/20, llama; Cora+CiteSeer: 4 LoRA seeds, PubMed seed 43 + WikiCS seed 42: 5 GNN repeats);
head hyper-parameters are tuned on VALIDATION (core.ensemble, select_split='val').
Rows -> results/made_learnable.csv (resumable).    python -u -m made_research.run_made_learnable"""
import os
import time

import pandas as pd
import torch

from made.core import Task
from made_research import ideas as I
from made_research.library import build_library
from made_research.run_more_datasets import JOBS, OUT, RepTask, head


def run(ds, split_seed, rep, llm='llama_3.2_1B'):
    t = Task(ds, llm, split_seed) if (ds in ('cora', 'citeseer') and rep == 0) else RepTask(ds, llm, split_seed, rep)
    Lib, meta = build_library(t)
    ax = [m['axis'] for m in meta]
    init_idx = [i for i, a in enumerate(ax) if a == 'init']
    vv = [I.score(t, l)['val'] for l in Lib]
    keep = [l for l, x in zip(Lib, vv) if x >= max(vv) - 5]
    rows = []

    def add(name, e, n_members):
        rows.append(dict(dataset=ds, split_seed=split_seed, rep=rep, method=name, val=e['val'], test=e['test'], f1=e['f1'], n_members=n_members, head=e['params']))

    add('D1 learnable (init axis, 5 members)', head(t, [Lib[i] for i in init_idx]), len(init_idx))
    add('MAD-E learnable (all 68)', head(t, list(Lib)), Lib.shape[0])
    add('MAD-E (screened) learnable', head(t, keep), len(keep))
    return rows


if __name__ == '__main__':
    path = os.path.join(OUT, 'made_learnable.csv')
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for ds, seeds in JOBS:
        reps = 1 if ds in ('cora', 'citeseer') else 5
        for s in seeds:
            for r in range(reps):
                if len(done) and ((done.dataset == ds) & (done.split_seed == s) & (done.rep == r)).any():
                    continue
                t0 = time.time()
                done = pd.concat([done, pd.DataFrame(run(ds, s, r))], ignore_index=True)
                done.to_csv(path, index=False)
                print(f'  made_learnable {ds} seed{s} rep{r}: {time.time() - t0:.0f}s', flush=True)
                torch.cuda.empty_cache()
