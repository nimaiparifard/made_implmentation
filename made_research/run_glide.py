"""Run GLIDE + baselines/ablations -> results/glide_<llm>.csv  (selection = leave-one-out validation accuracy only).
python -m made_research.run_glide [--llm llama_3.2_1B]
"""
import argparse
import os
import time

import pandas as pd
import torch

from made.core import Task, acc, ensemble
from made_research import ideas as I
from made_research.glide import Glide
from made_research.library import build_library

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def run_task(task):
    t0 = time.time()
    L, meta = build_library(task)
    ax = [m['axis'] for m in meta]
    rows = []

    def add(method, sc, extra=''):
        rows.append(dict(dataset=task.dataset, llm=task.llm, seed=task.seed, method=method, val=sc['val'], test=sc['test'], f1=sc['f1'], cfg=extra))

    sub = lambda axes: torch.tensor([i for i, a in enumerate(ax) if a in axes], device=L.device)
    D1 = L[sub({'init'})]
    add('D1 uniform', I.score(task, D1.mean(0)))
    e = ensemble(task, list(D1), ('learnable',))['learnable']
    add('D1 learnable', dict(val=e['val'], test=e['test'], f1=e['f1']))
    add('library uniform (%d)' % L.shape[0], I.score(task, L.mean(0)))
    # global weighting by validation accuracy (no locality)
    g = torch.tensor([acc(l.argmax(1), task.y, task.masks[1]) for l in L], device=L.device)
    best = None
    for k in (5, 10, 20, 40):
        top = g.topk(k).indices
        sc = I.score(task, L[top].mean(0))
        if best is None or sc['val'] > best[0]['val']:
            best = (sc, k)
    add('global top-k by val', best[0], f'k={best[1]}')
    cur, ch = I.caruana(task, list(L))
    add('Caruana selection', I.score(task, cur))
    corr = (L.argmax(2) == task.y[None])
    te = task.masks[2]
    add('oracle (any member right)', dict(val=float('nan'), test=100 * corr[:, te].any(0).float().mean().item(), f1=float('nan')))

    variants = [('GLIDE (all axes, graph+feature)', {'init', 'encoder', 'view', 'propagation', 'input', 'objective'}, (0.0, 0.5, 1.0)),
                ('GLIDE graph-only region', {'init', 'encoder', 'view', 'propagation', 'input', 'objective'}, (1.0,)),
                ('KNORA-like feature-only region', {'init', 'encoder', 'view', 'propagation', 'input', 'objective'}, (0.0,)),
                ('GLIDE, library = init only', {'init'}, (0.0, 0.5, 1.0)),
                ('GLIDE, library = init+encoder', {'init', 'encoder'}, (0.0, 0.5, 1.0)),
                ('GLIDE, library = init+encoder+view', {'init', 'encoder', 'view'}, (0.0, 0.5, 1.0))]
    for name, axes, lams in variants:
        idx = sub(axes)
        G = Glide(task, L[idx])
        # leave-one-out val accuracy is the ONLY selector; ties -> first (smallest k / smallest alpha)
        grid = G.grid(lams=lams, modes=(('topk', 3), ('topk', 8), ('topk', 20), ('soft', 10), ('soft', 30)) if len(idx) > 8 else (('topk', 2), ('topk', 3), ('soft', 10), ('soft', 30)))
        b = max(grid, key=lambda r: r['val'])
        add(name, b, f"a={b['alpha']},lam={b['lam']},kappa={b['kappa']},{b['mode']}{b['par']}")
        if name.startswith('GLIDE (all'):
            pd.DataFrame(grid).assign(dataset=task.dataset, seed=task.seed).to_csv(
                os.path.join(OUT, f'glide_grid_{task.llm}_{task.dataset}_{task.seed}.csv'), index=False)
    print(f'  {task.dataset} seed {task.seed}: {time.time() - t0:.0f}s', flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    ap.add_argument('--llm', default='llama_3.2_1B')
    a = ap.parse_args()
    path = os.path.join(OUT, f'glide_{a.llm}.csv')
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for ds in a.datasets:
        for s in a.seeds:
            if len(done) and ((done.dataset == ds) & (done.seed == s)).any():
                continue
            done = pd.concat([done, pd.DataFrame(run_task(Task(ds, a.llm, s)))], ignore_index=True)
            done.to_csv(path, index=False)


if __name__ == '__main__':
    main()
