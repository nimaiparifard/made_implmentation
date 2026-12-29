"""Run all quick ideas on cora/citeseer (4 seeds) and write made_research/results/ideas_all.csv.

python -m made_research.run_ideas [--llm llama_3.2_1B] [--seeds 42 43 44 45] [--datasets cora citeseer]
Config selection inside every idea = best validation accuracy of the uniform ensemble (test is only reported).
"""
import argparse
import os
import time

import pandas as pd

from made.core import Task, ensemble
from made_research import ideas as I

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def run_task(task):
    t0 = time.time()
    rows = []

    def add(idea, config, L=None, sc=None, learn=False):
        sc = sc or I.score(task, I.mean_logits(L))
        r = dict(dataset=task.dataset, llm=task.llm, seed=task.seed, idea=idea, config=config, n_members=len(L) if L else 0,
                 val=sc['val'], test=sc['test'], f1=sc['f1'])
        if learn and L:
            r['learnable_test'] = ensemble(task, L, ('learnable',))['learnable']['test']
        rows.append(r)
        return r

    D1 = I.d1_members(task)
    add('D1', 'baseline', D1, learn=True)

    def pool_idea(idea, pools):
        """pools: {config: logits list}; learnable head only for the validation-selected config."""
        sc = {c: I.score(task, I.mean_logits(L)) for c, L in pools.items()}
        best = max(sc, key=lambda c: sc[c]['val'])
        for c, L in pools.items():
            add(idea, c + (' *' if c == best else ''), L, sc[c], learn=(c == best))

    def score_idea(idea, scored):
        best = max(range(len(scored)), key=lambda k: scored[k]['val'])
        for k, r in enumerate(scored):
            rows.append(dict(dataset=task.dataset, llm=task.llm, seed=task.seed, idea=idea,
                             config=r['config'] + (' *' if k == best else ''), n_members=len(D1), val=r['val'], test=r['test'], f1=r['f1']))

    lib = list(D1)
    score_idea('I1 Correct&Smooth', I.i1_cs(task, D1))
    score_idea('I2 entropy-weighted', I.i2_entropy(task, D1))

    fus = I.i3_fusion(task)
    pool_idea('I3 early fusion', {'fusion x3': fus, 'D1 + fusion x3': D1 + fus})
    lib += fus

    ab = I.i4_abtt(task)
    pool_idea('I4 ABTT embeddings', {f'remove {d} PCs': L for d, L in ab.items()} | {f'D1 + remove {d} PCs': D1 + L for d, L in ab.items()})
    for L in ab.values():
        lib += L

    ap, sg = I.i5_prop(task)
    pool_idea('I5 APPNP/SIGN members', {'APPNP x5': ap, 'SIGN x5': sg, 'D1 + APPNP': D1 + ap, 'D1 + SIGN': D1 + sg, 'D1 + both': D1 + ap + sg})
    lib += ap + sg

    ncl = {f'lambda={lam}': I.i6_ncl(task, lam, task.seed * 100 + 80) for lam in (0.5, 1.0, 2.0)}
    pool_idea('I6 negative-correlation', ncl)
    for L in ncl.values():
        lib += L

    teacher = I.mean_logits(D1)
    ds = {f'beta={b},tau={t}': I.i7_distill(task, teacher, b, t, task.seed * 100 + 90) for b, t in ((0.5, 1.0), (1.0, 1.0), (1.0, 2.0))}
    pool_idea('I7 self-distillation', ds | {f'D1 + students({k})': D1 + v for k, v in ds.items()})
    for L in ds.values():
        lib += L

    cur, chosen = I.caruana(task, lib)
    add('I8 Caruana selection', f'library={len(lib)} picks={len(set(chosen))}', sc=I.score(task, cur))
    allmean = I.mean_logits(lib)
    add('I9 big pool uniform', f'{len(lib)} members', sc=I.score(task, allmean))
    S = I.sym_adj(task)
    cs = []
    for a1, a2, s in [(0.5, 0.3, 0.0), (0.5, 0.5, 0.0), (0.5, 0.7, 0.0), (0.5, 0.9, 0.0), (0.8, 0.5, 1.0), (0.8, 0.9, 1.0)]:
        G = I.correct_and_smooth(task, allmean, S, a1, a2, s)
        cs.append(dict(config=f'big pool + C&S a1={a1},a2={a2},s={s}', **I.score(task, G)))
    score_idea('I10 big pool + C&S', cs)
    print(f'  {task.dataset} seed {task.seed}: {time.time() - t0:.0f}s', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    ap.add_argument('--llm', default='llama_3.2_1B')
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f'ideas_all_{a.llm}.csv')
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for ds in a.datasets:
        for s in a.seeds:
            if len(done) and ((done.dataset == ds) & (done.seed == s)).any():
                continue
            rows = run_task(Task(ds, a.llm, s))
            done = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
            done.to_csv(path, index=False)


if __name__ == '__main__':
    main()
