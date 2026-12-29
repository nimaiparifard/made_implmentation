"""Low-label regime: members, C&S, MAD-E and GLIDE with only p% of the nodes as GNN training labels (and the same number as validation).

CAVEAT (important): the LoRA adapters that produced the embeddings were fine-tuned with the full 60% training labels, so the
embeddings already carry label information of all those nodes.  Only the GNN / ensemble stage is restricted here; this is NOT
a true low-label LLM pipeline.   -> results/lowlabel_<llm>.csv     python -m made_research.run_lowlabel
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch

from made.core import DEV, MEMBER_DIR, Task
from made_research import ideas as I
from made_research.glide import Glide
from made_research.library import build_library

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')


def lowlabel_task(llm, ds, seed, pct):
    t = Task(ds, llm, seed)
    rng = np.random.default_rng(1000 + seed)
    k = int(round(pct / 100 * t.n))
    tr_all, va_all = [m.nonzero().squeeze(1).cpu().numpy() for m in t.masks[:2]]
    tr = rng.choice(tr_all, size=min(k, len(tr_all)), replace=False)
    va = rng.choice(va_all, size=min(k, len(va_all)), replace=False)
    mk = lambda idx: torch.zeros(t.n, dtype=torch.bool, device=DEV).index_fill_(0, torch.as_tensor(idx, device=DEV), True)
    t.masks = (mk(tr), mk(va), t.masks[2])
    t.tag = f'_low{pct}'
    t.dir = os.path.join(MEMBER_DIR, ds, llm, f'seed{seed}_low{pct}')
    os.makedirs(t.dir, exist_ok=True)
    return t


def run(t, pct):
    L, meta = build_library(t)
    ax = [m['axis'] for m in meta]
    d1 = L[[i for i, a in enumerate(ax) if a == 'init']]
    rows = []
    def add(m, sc, cfg=''):
        rows.append(dict(dataset=t.dataset, llm=t.llm, seed=t.seed, pct=pct, n_train=int(t.masks[0].sum()), method=m, val=sc['val'], test=sc['test'], f1=sc['f1'], cfg=cfg))
    add('D1 uniform', I.score(t, d1.mean(0)))
    add('library uniform (MAD-E)', I.score(t, L.mean(0)))
    S = I.sym_adj(t)
    for name, X in (('D1', d1), ('library', L)):
        base = X.mean(0)
        best = None
        for a1, a2, s in [(0.5, 0.3, 0.0), (0.5, 0.5, 0.0), (0.5, 0.7, 0.0), (0.5, 0.9, 0.0), (0.8, 0.5, 1.0), (0.8, 0.9, 1.0)]:
            sc = I.score(t, I.correct_and_smooth(t, base, S, a1, a2, s))
            if best is None or sc['val'] > best[0]['val']:
                best = (sc, f'a1={a1},a2={a2},s={s}')
        add(f'{name} + Correct&Smooth', *best)
    for nm, lams in (('GLIDE (graph+feature)', (0.0, 0.5, 1.0)), ('GLIDE graph-only', (1.0,)), ('KNORA-like feature-only', (0.0,))):
        g = Glide(t, L)
        grid = g.grid(lams=lams)
        b = max(grid, key=lambda r: r['val'])
        add(nm, b, f"a={b['alpha']},lam={b['lam']},kappa={b['kappa']},{b['mode']}{b['par']}")
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--llm', default='llama_3.2_1B')
    ap.add_argument('--pcts', nargs='+', type=int, default=[2, 5, 10])
    a = ap.parse_args()
    path = os.path.join(OUT, f'lowlabel_{a.llm}.csv')
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for pct in a.pcts:
        for ds in ('cora', 'citeseer'):
            for s in (42, 43, 44, 45):
                if len(done) and ((done.dataset == ds) & (done.seed == s) & (done.pct == pct)).any():
                    continue
                t0 = time.time()
                done = pd.concat([done, pd.DataFrame(run(lowlabel_task(a.llm, ds, s, pct), pct))], ignore_index=True)
                done.to_csv(path, index=False)
                print(f'  {ds} seed {s} {pct}%: {time.time() - t0:.0f}s', flush=True)
