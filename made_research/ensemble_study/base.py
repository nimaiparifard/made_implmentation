"""Shared pieces of the ensemble-combiner study (classic ensemble-learning ideas applied to the saved MAD-E member logits).

Everything here runs on the CPU from the logits written by made_research.made_staged.export_axis (no GPU, no embeddings, no GNN training).

PROTOCOL (validation only, same as the rest of the project)
  * members' logits are fixed; a combiner may LEARN only from the VALIDATION nodes (the members' logits on train nodes are over-fitted, so they are not used)
  * every hyper-parameter of a learned combiner is chosen by stratified K-fold cross-validation INSIDE the validation nodes; the combiner is then refitted on all
    validation nodes; the TEST nodes are only used to report the result.  Column `val` of the result file = that cross-validated validation accuracy.
  * caveat (documented, not removable): the members chose their own best epoch on the validation nodes, so validation logits are slightly optimistic.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
torch.set_num_threads(int(os.environ.get('ES_THREADS', '4')))

from made_research.made_staged import store  # noqa: E402

_torch_load = torch.load


def _load_cpu(*args, **kw):
    """some dataset files were saved with CUDA tensors; this study never touches the GPU (it may be busy), so everything is mapped to the CPU"""
    kw.setdefault('map_location', 'cpu')
    return _torch_load(*args, **kw)


torch.load = _load_cpu

OUT_CSV = os.environ.get('ENSEMBLE_STUDY_CSV', os.path.join(ROOT, 'made_research', 'results', 'ensemble_study.csv'))
DEFAULT_COMBOS = [(d, s) for d in ('cora', 'citeseer') for s in (42, 43, 44, 45)]


class Ctx:
    """logits of the saved MAD-E members of one (dataset, seed) + labels, masks, graph.  All tensors on the CPU."""

    def __init__(self, dataset, seed, rep=0, llm='llama_3.2_1B', protocol='supervised', root=store.ROOT_DEFAULT):
        from common import load_graph_dataset_for_tape
        from torch_geometric.utils import to_undirected
        run = store.run_dir(dataset, llm, protocol, seed, rep, root)
        names, L, _, ax_of = store.load_axes(run, device='cpu')
        data, C, _ = load_graph_dataset_for_tape(dataset, 'cpu', re_split=1 if protocol == 'supervised' else 0, path_prefix=ROOT, seed=seed)
        self.dataset, self.seed, self.rep, self.protocol, self.C = dataset, seed, rep, protocol, C
        self.names, self.ax_of = names, ax_of
        self.axes = [a for a in store.AXES if a in ax_of]
        self.L = L.float()                                              # [M,N,C]
        self.P = F.softmax(self.L, 2)
        self.M, self.N = self.L.shape[0], self.L.shape[1]
        self.y = data.y.squeeze().cpu()
        self.tr, self.va, self.te = (getattr(data, f'{s}_mask').cpu() for s in ('train', 'val', 'test'))
        self.idx_va, self.idx_te = self.va.nonzero().squeeze(1), self.te.nonzero().squeeze(1)
        self.axis_index = {a: [i for i, x in enumerate(ax_of) if x == a] for a in self.axes}
        ei = to_undirected(data.edge_index.cpu())
        ei = ei[:, ei[0] != ei[1]]
        deg = torch.bincount(ei[0], minlength=self.N).float()
        self.deg = deg
        val = 1.0 / deg.clamp(min=1)[ei[0]]
        self.A = torch.sparse_coo_tensor(ei, val, (self.N, self.N)).coalesce()   # row-normalised adjacency (mean over neighbours)

    # ---- scoring
    def member_acc(self, idx):
        return (self.P[:, idx].argmax(2) == self.y[idx][None]).float().mean(1) * 100          # [M]

    def result(self, prob):
        """prob [N,C] (any non-negative scores) -> dict(test, f1)"""
        from sklearn.metrics import f1_score
        pred = prob.argmax(1)
        te = self.idx_te
        return dict(test=(pred[te] == self.y[te]).float().mean().item() * 100,
                    f1=float(f1_score(self.y[te].numpy(), pred[te].numpy(), average='macro')) * 100)

    def val_acc(self, prob):
        return (prob.argmax(1)[self.idx_va] == self.y[self.idx_va]).float().mean().item() * 100

    def axis_mean(self):
        """[K,N,C] mean probability of every axis (label-free summary of the 68 members)"""
        return torch.stack([self.P[self.axis_index[a]].mean(0) for a in self.axes])


# ---------------------------------------------------------------------------------------------------- result file
class Recorder:
    def __init__(self, path=OUT_CSV):
        self.path = path
        self.df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

    def done(self, ctx, method, variant):
        if not len(self.df):
            return False
        d = self.df
        rep_ok = (d.rep.fillna(0) == ctx.rep) if 'rep' in d else True
        return bool(((d.dataset == ctx.dataset) & (d.seed == ctx.seed) & rep_ok & (d.method == method) & (d.variant == variant)).any())

    def add(self, ctx, method, variant, val, res, n_used=None, params=None, seconds=0.0, extra=None):
        row = dict(dataset=ctx.dataset, seed=ctx.seed, rep=ctx.rep, method=method, variant=variant, val=val, test=res['test'], f1=res['f1'],
                   n_members_used=n_used if n_used is not None else ctx.M, params=json.dumps(params or {}, default=float), seconds=round(seconds, 1),
                   extra=json.dumps(extra or {}, default=float))
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.df.to_csv(self.path, index=False)
        print(f'  {ctx.dataset:9s} seed{ctx.seed} {method:9s} {variant:34s} val {val:6.2f}  test {res["test"]:6.2f}' + (f'  {params}' if params else ''), flush=True)


# ---------------------------------------------------------------------------------------------------- CV driver for learned combiners
def folds(ctx, k=5, seed=0):
    """stratified folds over the validation nodes -> list of (fit_idx, held_idx) in node ids"""
    from sklearn.model_selection import KFold, StratifiedKFold
    iv = ctx.idx_va.numpy()
    yv = ctx.y[ctx.idx_va].numpy()
    try:
        sp = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(iv, yv)
    except ValueError:
        sp = KFold(n_splits=k, shuffle=True, random_state=seed).split(iv)
    return [(torch.as_tensor(iv[a]), torch.as_tensor(iv[b])) for a, b in sp]


def cv_select(ctx, grid, fit, k=5):
    """grid: list of hyper-parameter dicts; fit(hp, fit_idx) -> predictor(idx) -> prob [len(idx),C].
    Chooses the hp with the best cross-validated accuracy on the VALIDATION nodes (ties: lower NLL), refits on all validation nodes and returns
    (best_hp, cv_acc, prob [N,C] for all nodes)."""
    fl = folds(ctx, k)
    best = None
    for hp in grid:
        corr, nll, n = 0.0, 0.0, 0
        for fit_idx, held in fl:
            pr = fit(hp, fit_idx)(held)
            yh = ctx.y[held]
            corr += (pr.argmax(1) == yh).sum().item()
            nll += -torch.log(pr[torch.arange(len(held)), yh].clamp(min=1e-9) / pr.sum(1).clamp(min=1e-9)).sum().item()
            n += len(held)
        key = (corr / n, -nll / n)
        if best is None or key > best[0]:
            best = (key, hp)
    hp = best[1]
    allidx = torch.arange(ctx.N)
    prob = fit(hp, ctx.idx_va)(allidx)
    return hp, best[0][0] * 100, prob


def run_methods(module_name, build, combos=None, force=False):
    """build(ctx) -> iterator of (variant, callable() -> (val, prob, n_used, params, extra)).  Handles resume, timing and the result file."""
    import argparse
    ap = argparse.ArgumentParser(description=f'ensemble study: {module_name}')
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    ap.add_argument('--combos', nargs='+', default=None, help="dataset:seed pairs that really have saved members, e.g. pubmed:43 wikics:42 (replaces --datasets x --seeds)")
    ap.add_argument('--reps', nargs='+', type=int, default=[0], help='GNN repeats of the saved runs (rep0, rep1, ...); every (dataset, seed, rep) is one unit')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    rec = Recorder()
    combos = [(c.split(':')[0], int(c.split(':')[1])) for c in a.combos] if a.combos else [(d, s) for d in a.datasets for s in a.seeds]
    todo = [(d, s, r) for d, s in combos for r in a.reps]
    for k, (d, s, r) in enumerate(todo, 1):
        print(f'### {module_name}  [{k}/{len(todo)}]  {d} seed {s} rep {r}', flush=True)
        if not os.path.isdir(store.run_dir(d, 'llama_3.2_1B', 'supervised', s, r)):
            print(f'    no saved members under {store.run_dir(d, "llama_3.2_1B", "supervised", s, r)} - skipped (run run_made_staged.bat for this combination)', flush=True)
            continue
        ctx = Ctx(d, s, rep=r)
        for variant, job in build(ctx):
            if not (a.force or force) and rec.done(ctx, module_name, variant):
                continue
            t0 = time.time()
            val, prob, n_used, params, extra = job()
            rec.add(ctx, module_name, variant, val, ctx.result(prob), n_used, params, time.time() - t0, extra)
