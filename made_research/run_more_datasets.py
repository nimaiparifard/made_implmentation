"""Main comparison (pre-registered): MAD-E (68-member library, uniform) vs DIVERGE-1 (5 SAGE, uniform), supervised 60/20/20, plus in-protocol baselines.
Datasets: cora, citeseer (LoRA seeds 42-45), pubmed (seed 43), wikics (seed 42); llama_3.2_1B.  Only one LoRA fine-tuning exists for pubmed/wikics,
so their repeats vary the GNN seed only.   All selections on VALIDATION.   Rows -> results/more_datasets.csv (resumable)

    python -m made_research.run_more_datasets [--reps 5]

Baselines (same split, same validation protocol; published numbers use other splits and are NOT comparable):
  LoRA-LLM best-val init      the fine-tuned LLM's own classifier (cached logits of the best-validation init)
  LoRA-LLM logit mean         mean of the 5 inits' LLM logits
  frozen LLM + SAGE           GNN on NON-fine-tuned LLM embeddings
  STAGE-like (frozen)         uniform ensemble of SAGE/GCN/GAT/MLP on NON-fine-tuned LLM embeddings (STAGE's recipe, our protocol)
  D1 best single (val)        best member of DIVERGE-1 on validation
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from made.core import DEV, Spec, Task, acc, build_pool, ensemble, pool_diverge1, pool_made, tuned_rel, MEMBER_DIR
from made_research import ideas as I
from made_research.library import build_library

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = [('cora', [42, 43, 44, 45]), ('citeseer', [42, 43, 44, 45]), ('pubmed', [43]), ('wikics', [42])]


class RepTask(Task):
    """Task whose GNN training seeds depend on `rep` (embeddings / split stay those of the LoRA seed)."""

    def __init__(self, dataset, llm, split_seed, rep):
        super().__init__(dataset, llm, split_seed)
        self.split_seed, self.rep = split_seed, rep
        self.seed = split_seed * 100 + rep
        self.dir = os.path.join(MEMBER_DIR, dataset, llm, f'seed{split_seed}_rep{rep}')
        os.makedirs(self.dir, exist_ok=True)
        self.tag = f'_rep{rep}'

    def hp(self, enc):
        s, self.seed = self.seed, self.split_seed          # hyper-parameter json lookup uses the split seed
        try:
            return super().hp(enc)
        finally:
            self.seed = s


def head(t, logits, approach='learnable'):
    """Learnable ensemble head with the SPLIT seed.  core.ensemble passes task.seed to the head trainer, which draws the 60/20/20 split from it;
    RepTask.seed = split_seed*100+rep would silently pick ANOTHER split (60% of its test nodes were LoRA-train nodes -> inflated accuracy)."""
    s = t.seed
    if hasattr(t, 'split_seed'):
        t.seed = t.split_seed
    try:
        return ensemble(t, list(logits), (approach,))[approach]
    finally:
        t.seed = s


def frozen_embedding(ds, llm):
    d = torch.load(os.path.join(ROOT, 'artifacts', 'cache', f'{llm}_{ds}_seqcls_pool-mean_based_model.pt'), weights_only=False, map_location='cpu')
    return d['embeddings'].float()


def run(ds, split_seed, rep, llm='llama_3.2_1B'):
    t = Task(ds, llm, split_seed) if (ds in ('cora', 'citeseer') and rep == 0) else RepTask(ds, llm, split_seed, rep)   # re-use the cached supervised members
    rows = []

    def add(m, sc, **kw):
        rows.append(dict(dataset=ds, split_seed=split_seed, rep=rep, method=m, val=sc['val'], test=sc['test'], f1=sc.get('f1', np.nan), **kw))

    L1, _ = build_pool(t, pool_diverge1(t.inits), verbose=False)
    add('D1 uniform', I.score(t, I.mean_logits(L1)))
    v = [I.score(t, l)['val'] for l in L1]
    add('D1 best single (val)', I.score(t, L1[int(np.argmax(v))]))
    e = head(t, L1, 'learnable')
    add('D1 learnable', e)
    m, model = tuned_rel(ds, llm)
    L2, _ = build_pool(t, pool_made(t.inits, s2=True, s3=False, s4=True, rel_method=m, rel_model=model), verbose=False)
    add('D2 uniform (S2+S4)', I.score(t, I.mean_logits(L2)))
    Lib, meta = build_library(t)
    add('MAD-E uniform', I.score(t, Lib.mean(0)))
    vv = [I.score(t, l)['val'] for l in Lib]
    keep = [l for l, x in zip(Lib, vv) if x >= max(vv) - 5]
    add('MAD-E (screened)', I.score(t, I.mean_logits(keep)), n_kept=len(keep))
    if rep == 0:                                           # baselines do not depend on the GNN seed of the library
        # fine-tuned LLM's own classifier
        lg = [torch.load(os.path.join(ROOT, 'artifacts', 'cache', f'{llm}_{ds}_seqcls_lora_init-{i}_pool-mean_seed{split_seed}_semi_supervised.pt'),
                         weights_only=False, map_location='cpu')['logits'].float().to(DEV) for i in t.inits]
        vl = [I.score(t, l)['val'] for l in lg]
        add('LoRA-LLM best-val init', I.score(t, lg[int(np.argmax(vl))]))
        add('LoRA-LLM logit mean', I.score(t, I.mean_logits(lg)))
        # frozen (not fine-tuned) LLM embeddings
        try:
            t.embs = {'frozen': frozen_embedding(ds, llm)}
            t.inits = ['frozen']
            t._hp = {}
            Lf, _ = build_pool(t, [Spec('frozen', e_, 'orig') for e_ in ('SAGE', 'GCN', 'GAT', 'MLP')], verbose=False)
            add('frozen LLM + SAGE', I.score(t, Lf[0]))
            add('STAGE-like (frozen) uniform', I.score(t, I.mean_logits(Lf)))
        except FileNotFoundError:
            pass
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--datasets', nargs='+', default=[j[0] for j in JOBS])
    a = ap.parse_args()
    path = os.path.join(OUT, 'more_datasets.csv')
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for ds, seeds in JOBS:
        if ds not in a.datasets:
            continue
        reps = 1 if ds in ('cora', 'citeseer') else a.reps
        for s in seeds:
            for r in range(reps):
                if len(done) and ((done.dataset == ds) & (done.split_seed == s) & (done.rep == r)).any():
                    continue
                t0 = time.time()
                done = pd.concat([done, pd.DataFrame(run(ds, s, r))], ignore_index=True)
                done.to_csv(path, index=False)
                print(f'  {ds} seed{s} rep{r}: {time.time() - t0:.0f}s', flush=True)
                torch.cuda.empty_cache()
