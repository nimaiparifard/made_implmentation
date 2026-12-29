"""Multi-LLM ensembles versus DIVERGE-1, with the SAME GNN (SAGE), the same graph, the same split and the same hyper-parameters; only the source of the diversity differs.

pools (every member = SAGE on ONE cached LoRA embedding, original graph)
  D1:<llm>      5 LoRA inits of one LLM                        (llama = DIVERGE-1 itself; the other LLMs are the same recipe on another backbone)
  LLMdiv:<init> the 5 LLMs, all fine-tuned with the SAME init  (diversity from the backbone, not from the init)
  mixed         every (LLM, init) member, 25                   (both sources of diversity)
every pool is ensembled as uniform logit mean, screened mean (members within 5 val points of the best), best single member by val, and the learnable head (val-selected).
Per-member rows (kind = member) are written too, so that quality and diversity of the pools can be separated afterwards.

protocol sup  : supervised 60/20/20, unit = (dataset, seed); LoRA seed s was fine-tuned on split s, GNN tested on split s          (no pool mixes seeds)
protocol semi : public split, unit = (dataset, LoRA replica 42/43/44, GNN repeat); replica 42 of llama is the original un-seeded run
Rows -> results/multi_llm.csv (resumable).    python -m made_research.multi_llm.run_multi_llm --proto sup --datasets cora --seeds 42
"""
import argparse
import gc
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from made import core  # noqa: E402
from made.core import MEMBER_DIR, Spec, Task, build_pool, diversity_stats, ensemble, append_csv  # noqa: E402
from made_research import ideas as I  # noqa: E402
from made_research.multi_llm.common import HP_LLM, INITS, LLMS, SEEDS, cache_file  # noqa: E402

core.SPARSE_AGG = True            # no [E, F] message tensors (core.agg_graph); the graphs here are small, but this keeps one code path for every dataset
OUT = os.environ.get('MULTI_LLM_OUT') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'multi_llm.csv')   # env override: smoke tests


def load_emb(llm, ds, init, proto, seed):
    p = cache_file(llm, ds, init, proto, seed)
    if not os.path.exists(p):
        return None
    return torch.load(p, weights_only=False, map_location='cpu')['embeddings'].float()


def base_task(proto, ds, seed, rep):
    """A task that carries the graph, split, labels and GNN hyper-parameters of the HP_LLM (llama) pipeline; the embeddings are swapped per pool."""
    if proto == 'sup':
        return Task(ds, HP_LLM, seed, inits=INITS[:1], lp_repeats=1)
    from tags_data_augmentation.semi_study.semi_task import SemiTask
    return SemiTask(ds, llm=HP_LLM, arm='base', repeat=rep, lora_seed=(None if seed == 42 else seed), inits=INITS[:1], lp_repeats=1)


def set_pool(t, proto, ds, seed, rep, tag, embs):
    t.embs, t.inits = dict(embs), list(embs)
    t._noise, t._scores = {}, {}
    t.dir = os.path.join(MEMBER_DIR, 'multi_llm', proto, ds, tag, f'seed{seed}' + (f'_rep{rep}' if proto == 'semi' else ''))
    os.makedirs(t.dir, exist_ok=True)


def head_ensemble(t, proto, L):
    if proto == 'sup':
        return ensemble(t, L, ('learnable',))['learnable']
    from tags_data_augmentation.semi_study.semi_task import ensemble_val
    return ensemble_val(t, L, ('learnable',))['learnable']


def pool_rows(t, proto, ds, seed, rep, name, kind, init, L, info):
    base = dict(proto=proto, dataset=ds, seed=seed, rep=rep, pool=name, kind=kind, init=init, n=len(L))
    div = diversity_stats(t, L)
    div = dict(mean_member=div['mean_member'], oracle=div['oracle'], disagreement=div['disagreement'], q_stat=div['q_stat'])
    v = [I.score(t, l)['val'] for l in L]
    keep = [l for l, x in zip(L, v) if x >= max(v) - 5]
    rows = []
    for method, sc in (('uniform', I.score(t, I.mean_logits(L))), ('screened', I.score(t, I.mean_logits(keep))), ('best_single_val', I.score(t, L[int(np.argmax(v))]))):
        rows.append(dict(base, method=method, val=sc['val'], test=sc['test'], f1=sc['f1'], n_kept=len(keep) if method == 'screened' else len(L), **div))
    try:
        r = head_ensemble(t, proto, L)
        rows.append(dict(base, method='learnable', val=r['val'], test=r['test'], f1=r['f1'], n_kept=len(L), **div))
    except Exception as ex:                                    # the head is optional; never lose the other rows
        print(f'    learnable head failed for {name}: {type(ex).__name__}: {str(ex)[:100]}', flush=True)
    return rows


def run_unit(proto, ds, seed, rep):
    t = base_task(proto, ds, seed, rep)
    emb = {(m, i): load_emb(m, ds, i, proto, seed) for m in LLMS for i in INITS}
    emb = {k: v for k, v in emb.items() if v is not None}
    rows, seen = [], set()

    def pool(name, kind, init, keys):
        nonlocal rows
        if len(keys) < 3:
            print(f'  skip {name}: only {len(keys)} members available', flush=True)
            return
        set_pool(t, proto, ds, seed, rep, name.replace(':', '-'), {lab: emb[k] for lab, k in keys})
        L, info = build_pool(t, [Spec(lab, 'SAGE', 'orig') for lab, _ in keys], verbose=False)
        for (lab, k), r in zip(keys, info):
            if k not in seen:
                seen.add(k)
                rows.append(dict(proto=proto, dataset=ds, seed=seed, rep=rep, pool=f'member:{k[0]}:{k[1]}', kind='member', init=k[1], n=1, method='member', val=r['val'], test=r['test'],
                                 f1=np.nan, llm=k[0]))
        rows += pool_rows(t, proto, ds, seed, rep, name, kind, init, L, info)
        del L
        gc.collect()
        torch.cuda.empty_cache()

    for m in LLMS:
        pool(f'D1:{m}', 'D1', 'all', [(i, (m, i)) for i in INITS if (m, i) in emb])
    for i in INITS:
        pool(f'LLMdiv:{i}', 'LLMdiv', i, [(m, (m, i)) for m in LLMS if (m, i) in emb] if all((m, i) in emb for m in LLMS) else [])
    pool('mixed', 'mixed', 'all', [(f'{m}@{i}', (m, i)) for m in LLMS for i in INITS if (m, i) in emb])
    for r in rows:
        r.setdefault('llm', '')
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--proto', choices=['sup', 'semi'], default='sup')
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    ap.add_argument('--seeds', nargs='+', type=int, default=None)
    ap.add_argument('--reps', nargs='+', type=int, default=[0])
    ap.add_argument('--todo', action='store_true', help='print the units that are not in the result file and stop')
    a = ap.parse_args()
    done = pd.read_csv(OUT) if os.path.exists(OUT) else pd.DataFrame()
    for ds in a.datasets:
        for s in (a.seeds or SEEDS[a.proto]):
            for r in a.reps:
                if len(done) and ((done.proto == a.proto) & (done.dataset == ds) & (done.seed == s) & (done.rep == r)).any():
                    continue
                if a.todo:
                    print(a.proto, ds, s, r)
                    continue
                t0 = time.time()
                rows = run_unit(a.proto, ds, s, r)
                if not rows:
                    print(f'  {a.proto} {ds} seed{s} rep{r}: nothing to evaluate (no embedding caches yet)', flush=True)
                    continue
                append_csv(OUT, rows)
                done = pd.read_csv(OUT)
                print(f'  {a.proto} {ds} seed{s} rep{r}: {len(rows)} rows, {time.time() - t0:.0f}s', flush=True)
