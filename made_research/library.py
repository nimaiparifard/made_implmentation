"""Diversity library: one big, labelled pool of members built from every diversity axis we can create on the cached
LoRA embeddings of a Task.  Cached on disk (cache/lib_<llm>_<dataset>_<seed>.pt) so that method experiments are fast.

axes (meta['axis']):
  init        SAGE on each LoRA-init embedding               (DIVERGE-1)
  encoder     other GNN encoders (GCN/GAT/GIN/TransformerConv/MLP) per init     (S2)
  view        SAGE on a refined graph / RGCN on a multi-relation graph          (S3/S4)
  propagation APPNP and SIGN members (long-range, decoupled propagation)
  input       early fusion of all inits / ABTT-processed embeddings
  objective   negative-correlation joint training / ensemble self-distillation
"""
import gc
import os

import torch

from made.core import DEV, ENCODERS, Spec, build_pool, ref_view, rel_view, tuned_rel, pool_diverge1
from made_research import ideas as I

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'cache')


ORDER = ['init', 'encoder', 'view', 'input', 'propagation', 'objective']       # order of the members in the stacked library (unchanged since the first version)


def _free():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _path(task, suffix=''):
    return os.path.join(CACHE, f'lib_{task.llm}_{task.dataset}_{task.seed}{getattr(task, "tag", "")}{suffix}.pt')


def build_axis(task, axis):
    """logits list (on DEV) and meta of ONE axis; cached per axis (lib_..._<axis>.pt), so the axes can be built in separate processes
    (made_research.lowlabel_true.run_eval --stage axis) and the GPU memory of one axis never piles up on the next."""
    path = _path(task, f'__{axis}')
    if os.path.exists(path):
        d = torch.load(path, weights_only=False, map_location='cpu')
        return [l.to(DEV) for l in d['logits']], d['meta']
    L, meta = [], []

    def add(logits, ax, name):
        for k, l in enumerate(logits):
            L.append(l.to(DEV))
            meta.append(dict(axis=ax, name=f'{name}{k}'))

    if axis == 'init':
        lg, rows = build_pool(task, [Spec(i, 'SAGE', 'orig') for i in task.inits], verbose=False)
        for l, r in zip(lg, rows):
            L.append(l); meta.append(dict(axis='init', name=f"SAGE/{r['init']}"))
    elif axis == 'encoder':
        lg, rows = build_pool(task, [Spec(i, e, 'orig') for i in task.inits for e in ENCODERS if e != 'SAGE'], verbose=False)
        for l, r in zip(lg, rows):
            L.append(l); meta.append(dict(axis='encoder', name=f"{r['enc']}/{r['init']}"))
    elif axis == 'view':
        m, model = tuned_rel(task.dataset, task.llm)
        specs = [Spec(i, model, rel_view(m)) for i in task.inits] + [Spec(i, 'SAGE', ref_view()) for i in task.inits]
        lg, rows = build_pool(task, specs, verbose=False)
        for l, r in zip(lg, rows):
            L.append(l); meta.append(dict(axis='view', name=f"{r['enc']}:{r['view'].split('|')[0]}/{r['init']}"))
    elif axis == 'input':
        add(I.i3_fusion(task), 'input', 'fusion')
        add(I.i4_abtt(task, ds=(2,))[2], 'input', 'abtt2_')
    elif axis == 'propagation':
        ap, sg = I.i5_prop(task)
        add(ap, 'propagation', 'appnp'); add(sg, 'propagation', 'sign')
    elif axis == 'objective':
        d1, _ = build_axis(task, 'init')                      # the distillation teacher = the (cached) init axis
        add(I.i6_ncl(task, 1.0, task.seed * 100 + 80), 'objective', 'ncl')
        add(I.i7_distill(task, I.mean_logits(d1), 0.5, 1.0, task.seed * 100 + 90), 'objective', 'distill')
    else:
        raise ValueError(axis)
    os.makedirs(CACHE, exist_ok=True)
    torch.save(dict(logits=torch.stack(L).cpu(), meta=meta), path)
    return L, meta


def build_library(task):
    path = _path(task)
    if os.path.exists(path):
        d = torch.load(path, weights_only=False)
        return d['logits'].to(DEV), d['meta']
    L, meta = [], []
    for axis in ORDER:
        lg, mt = build_axis(task, axis)
        L += [l.cpu() for l in lg]
        meta += mt
        del lg
        _free()
    st = torch.stack(L)
    torch.save(dict(logits=st, meta=meta), path)
    return st.to(DEV), meta
