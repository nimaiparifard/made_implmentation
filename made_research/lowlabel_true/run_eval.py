"""Evaluate D1 / D2 / MAD-E / GLIDE (+ baselines) in the TRUE low-label regime: the LoRA adapters themselves were fine-tuned with pct% labels
(train_lowlabel.py), and the GNN/ensemble stage uses the SAME few labelled nodes (train) and the same number of validation nodes.
test = the seed's full 20% test set.   Selections on VALIDATION only (validation = k nodes, so this is noisy by design).
Rows -> results/lowlabel_true.csv (resumable).    python -m made_research.lowlabel_true.run_eval
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from common import load_graph_dataset_for_tape  # noqa: E402
from made import core  # noqa: E402
from made.core import DEV, MEMBER_DIR, Spec, Task, build_pool, pool_diverge1, pool_made, tuned_rel  # noqa: E402
from made_research import ideas as I  # noqa: E402
from made_research.glide import Glide  # noqa: E402
from made_research.library import ORDER, _free, build_axis, build_library  # noqa: E402
from made_research.lowlabel_true.train_lowlabel import cache_path, lowlabel_masks  # noqa: E402
from tags_data_augmentation.semi_study.semi_task import SemiTask  # noqa: E402

core.SPARSE_AGG = True            # SAGE / GIN: sparse aggregation, no [E, F] message tensor (core.agg_graph): the big datasets do not fit a 12 GB card otherwise
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
INITS = ['pissa', 'orthogonal', 'gaussian', 'loftq', 'eva']


class LowTask(Task):
    hp = SemiTask.hp                         # few-label GNN hyper-parameters (the *_semi_supervised.json files), not the supervised ones

    def __init__(self, dataset, seed, pct, llm='llama_3.2_1B'):
        from structure_refinement.denoise_utils import unique_undirected
        self.dataset, self.llm, self.seed, self.force, self.lp_repeats = dataset, llm, seed, False, 1
        self.hp_file = None                  # SemiTask.hp reads it (per-arm tuned hp); the low-label study uses the plain few-label json
        self.pct, self.tag = pct, f'_ll{pct}'
        self.dir = os.path.join(MEMBER_DIR, 'lowlabel_true', dataset, llm, f'p{pct}', f'seed{seed}')
        os.makedirs(self.dir, exist_ok=True)
        data, C, texts = load_graph_dataset_for_tape(dataset, 'cpu', re_split=1, path_prefix=ROOT, seed=seed)
        tr, va, te, k = lowlabel_masks(data, seed, pct)
        self.k, self.C, self.n = k, C, data.num_nodes
        self.y = data.y.squeeze().to(DEV)
        self.masks = tuple(m.to(DEV) for m in (tr, va, te))
        self.und = unique_undirected(data.edge_index)
        self.texts, self.data = list(texts), data
        self.embs, self.inits, self.llm_logits = {}, [], {}
        for i in INITS:
            d = torch.load(cache_path(llm, dataset, pct, seed, i), weights_only=False, map_location='cpu')
            self.embs[i] = d['embeddings'].float()
            self.llm_logits[i] = d['logits'].float().to(DEV)
            self.inits.append(i)
        self._noise, self._scores, self._hp = {}, {}, {}


def frozen_emb(ds, llm):
    return torch.load(os.path.join(ROOT, 'artifacts', 'cache', f'{llm}_{ds}_seqcls_pool-mean_based_model.pt'), weights_only=False, map_location='cpu')['embeddings'].float()


def run(ds, seed, pct, glide=True):
    t = LowTask(ds, seed, pct)
    rows = []

    def add(m, sc, **kw):
        rows.append(dict(dataset=ds, seed=seed, pct=pct, n_train=t.k, method=m, val=sc['val'], test=sc['test'], f1=sc.get('f1', np.nan), **kw))

    def screened(L, name):
        v = [I.score(t, l)['val'] for l in L]
        keep = [l for l, x in zip(L, v) if x >= max(v) - 5]
        add(name, I.score(t, I.mean_logits(keep)), n_kept=len(keep), n_total=len(L))

    L1, _ = build_pool(t, pool_diverge1(t.inits), verbose=False)
    _free()
    add('D1 uniform', I.score(t, I.mean_logits(L1)))
    screened(L1, 'D1 uniform (screened)')
    v = [I.score(t, l)['val'] for l in L1]
    add('D1 best single (val)', I.score(t, L1[int(np.argmax(v))]))
    m, model = tuned_rel(ds, t.llm)
    L2, _ = build_pool(t, pool_made(t.inits, s2=True, s3=False, s4=True, rel_method=m, rel_model=model), verbose=False)
    add('D2 uniform (S2+S4)', I.score(t, I.mean_logits(L2)))
    screened(L2, 'D2 uniform (screened)')
    _free()
    Lib, meta = build_library(t)
    _free()
    add('MAD-E uniform', I.score(t, Lib.mean(0)))
    screened(list(Lib), 'MAD-E (screened)')
    for nm, lams in ((('GLIDE (graph+feature)', (0.0, 0.5, 1.0)), ('GLIDE graph-only', (1.0,))) if glide else ()):
        g = Glide(t, Lib)
        grid = g.grid(lams=lams)
        b = max(grid, key=lambda r: r['val'])
        add(nm, b)
    # baselines in the same regime
    lg = [t.llm_logits[i] for i in t.inits]
    vl = [I.score(t, l)['val'] for l in lg]
    add('LoRA-LLM best-val init', I.score(t, lg[int(np.argmax(vl))]))
    add('LoRA-LLM logit mean', I.score(t, I.mean_logits(lg)))
    t.embs, t.inits, t._hp = {'frozen': frozen_emb(ds, t.llm)}, ['frozen'], {}
    Lf, _ = build_pool(t, [Spec('frozen', e_, 'orig') for e_ in ('SAGE', 'GCN', 'GAT', 'MLP')], verbose=False)
    add('frozen LLM + SAGE', I.score(t, Lf[0]))
    add('STAGE-like (frozen) uniform', I.score(t, I.mean_logits(Lf)))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--pcts', nargs='+', type=int, default=[2, 5])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    ap.add_argument('--no_glide', action='store_true', help='skip GLIDE (dense n x n matrices; negative result anyway) for the big datasets')
    ap.add_argument('--stage', default='all', choices=['all', 'axis', 'final'],
                    help="all: everything in this process (old behaviour); axis: build ONE axis of the library (--axis) and stop, so that every axis is its own process; "
                         "final: D1 / D2 pools, MAD-E from the cached axes, baselines -> result rows")
    ap.add_argument('--axis', default=None, choices=ORDER)
    ap.add_argument('--todo', action='store_true', help='print the (dataset seed pct) units that are not in the result file and stop')
    a = ap.parse_args()
    path = os.path.join(OUT, 'lowlabel_true.csv')
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    for pct in a.pcts:
        for ds in a.datasets:
            for s in a.seeds:
                if len(done) and ((done.dataset == ds) & (done.seed == s) & (done.pct == pct)).any():
                    continue
                if a.todo:
                    print(ds, s, pct)
                    continue
                t0 = time.time()
                if a.stage == 'axis':
                    t = LowTask(ds, s, pct)
                    build_axis(t, a.axis)                        # cached per axis; the process ends, so no GPU memory is carried to the next axis
                    print(f'  {ds} p{pct} seed{s} axis {a.axis}: {time.time() - t0:.0f}s', flush=True)
                    continue
                done = pd.concat([done, pd.DataFrame(run(ds, s, pct, glide=not a.no_glide))], ignore_index=True)
                done.to_csv(path, index=False)
                print(f'  {ds} p{pct} seed{s}: {time.time() - t0:.0f}s', flush=True)
                _free()
