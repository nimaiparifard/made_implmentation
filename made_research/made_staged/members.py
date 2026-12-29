"""
MAD-E members, one AXIS at a time.  Every job trains ONE member (or one joint group) and returns logits + best-epoch weights, so that export_axis.py can
save them separately (see store.py) and combine.py can ensemble the saved logits later, without any embedding / GNN in memory.

axis          members (per LoRA init unless noted)
init          SAGE on the init embedding                                       (= DIVERGE-1)
encoder       GCN, GAT, GIN, TransformerConv, MLP                              (stage 2)
view          SAGE on the refined graph, RGCN on the multi-relation graph      (stages 3 + 4)
propagation   APPNP, SIGN (MLP on [X, SX, S^2 X], sparse S)
input         3 x SAGE on the concatenation of all inits, SAGE on ABTT(embedding, 2 PCs)
objective     negative-correlation joint training (5), self-distillation from the init axis (5)
"""
import contextlib
import time
import zlib

import torch
import torch.nn as nn
import torch.nn.functional as F

from made import core
from made.core import DEV, ENCODERS, MLP, Spec, acc, build_encoder, ref_view, rel_view, set_all_seeds, tuned_rel
from made_research import ideas as I
from made_research.made_staged import store


def member_seed(task, name):
    return task.seed * 100 + zlib.crc32(name.encode()) % 97


# ----------------------------------------------------------------------------------------------------------- training loop that keeps the weights
def _snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def train_loop_state(model, fwd, y, masks, hp, seed):
    """core.train_loop + best-validation-epoch state_dict."""
    tr, va, te = masks
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    best_v, best_t, best, best_sd, bad, ep = -1.0, 0.0, None, None, 0, 0
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for ep in range(1, int(hp['epochs']) + 1):
        model.train(); opt.zero_grad()
        F.cross_entropy(fwd(model)[tr], y[tr]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = fwd(model)
            pred = out.argmax(1)
            v, t = acc(pred, y, va), acc(pred, y, te)
        if v > best_v:
            best_v, best_t, best, best_sd, bad = v, t, out.detach().float().clone(), _snapshot(model), 0
        else:
            bad += 1
            if bad >= int(hp['early_stop']):
                break
    return dict(logits=best.cpu(), val=best_v, test=best_t, epochs=ep, time=time.time() - t0, state_dict=best_sd,
                peak_mb=(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0.0)


@contextlib.contextmanager
def keep_state():
    """make made.core.train_member return best-epoch weights as well (core.train_loop is looked up at call time)."""
    old = core.train_loop
    core.train_loop = train_loop_state
    try:
        yield
    finally:
        core.train_loop = old


def fit(task, model, fwd, name):
    hp = task.hp('SAGE')
    seed = member_seed(task, name)
    set_all_seeds(seed)
    model.to(DEV)
    return train_loop_state(model, fwd, task.y, task.masks, hp, seed)


def sparse_norm_adj(task):
    """D^-1/2 (A+I) D^-1/2 as a sparse COO tensor (no dense n x n matrix)."""
    n = task.n
    u = task.und.to(DEV)
    ar = torch.arange(n, device=DEV)
    row = torch.cat([u[0], u[1], ar])
    col = torch.cat([u[1], u[0], ar])
    deg = torch.bincount(row, minlength=n).float()
    val = (deg[row] * deg[col]).pow(-0.5)
    return torch.sparse_coo_tensor(torch.stack([row, col]), val, (n, n)).coalesce()


def agg_adj(task):
    """cached sparse graph argument for SAGE (see core.agg_graph: no [E, F] message tensor; same result as the edge_index)"""
    if getattr(task, '_agg_adj', None) is None:
        task._agg_adj = core.agg_graph(I.edge_index(task), task.n, 'SAGE') if core.SPARSE_AGG else I.edge_index(task)
    return task._agg_adj


# ----------------------------------------------------------------------------------------------------------- jobs
def _from_core(res, task, kind, extra=None):
    recipe = dict(kind=kind, spec=res['spec'], n_edges=res.get('n_edges'), relations=res.get('relations'))
    recipe.update(extra or {})
    return dict(logits=res['logits'], val=res['val'], test=res['test'], epochs=res['epochs'], time=res['time'], peak_mb=res.get('peak_mb'),
                state_dict=res.get('state_dict'), recipe=recipe, input_dim=None)


def _core_job(task, spec, kind):
    def run():
        task.force = True                                            # always (re)train: we only get here when the exported member is missing/stale
        with keep_state():
            res = core.train_member(task, spec)
        out = _from_core(res, task, kind)
        out['input_dim'] = int(task.embs[spec.init].shape[1])
        return out
    return run


def _own_job(task, name, kind, make):
    """make() -> (model, fwd, input_dim, recipe_extra)"""
    def run():
        model, fwd, din, extra = make()
        r = fit(task, model, fwd, name)
        r['recipe'] = dict(kind=kind, **extra)
        r['input_dim'] = din
        return r
    return run


def jobs(task, axis, run_dir=None):
    """-> list of (member_name, job_fn, group) ; job_fn() returns one dict, or {member: dict} for a joint group (group != None)."""
    inits = task.inits
    hp = task.hp('SAGE')
    C = task.C
    out = []
    if axis == 'init':
        for i in inits:
            out.append((f'SAGE_{i}', _core_job(task, Spec(i, 'SAGE', 'orig'), 'core'), None))
    elif axis == 'encoder':
        for i in inits:
            for enc in ENCODERS:
                if enc != 'SAGE':
                    out.append((f'{enc}_{i}', _core_job(task, Spec(i, enc, 'orig'), 'core'), None))
    elif axis == 'view':
        m, model = tuned_rel(task.dataset, task.llm)
        for i in inits:
            out.append((f'SAGE_refined_{i}', _core_job(task, Spec(i, 'SAGE', ref_view()), 'core'), None))
            out.append((f'{model}_{m}_{i}', _core_job(task, Spec(i, model, rel_view(m)), 'core'), None))
    elif axis == 'propagation':
        ei_cache = {}

        def ei():
            if 'e' not in ei_cache:
                ei_cache['e'] = I.edge_index(task)
            return ei_cache['e']

        for i in inits:
            def mk_appnp(i=i):
                x = task.embs[i].to(DEV)
                return I.APPNPNet(x.shape[1], hp['hidden_dim'], C, hp['dropout']), (lambda m, x=x: m(x, ei())), x.shape[1], dict(init=i, enc='APPNP')
            out.append((f'APPNP_{i}', _own_job(task, f'APPNP_{i}', 'own', mk_appnp), None))

            def mk_sign(i=i):
                x = task.embs[i].to(DEV)
                S = sparse_norm_adj(task)
                x1 = torch.sparse.mm(S, x)
                xs = torch.cat([x, x1, torch.sparse.mm(S, x1)], 1)
                del S, x1
                return MLP(xs.shape[1], hp['hidden_dim'], C, 2, hp['dropout']), (lambda m, xs=xs: m(xs)), xs.shape[1], dict(init=i, enc='SIGN-MLP', hops=2)
            out.append((f'SIGN_{i}', _own_job(task, f'SIGN_{i}', 'own', mk_sign), None))
    elif axis == 'input':
        for g in range(3):
            def mk_fus(g=g):
                x = torch.cat([task.embs[i] for i in inits], 1).to(DEV)
                return build_encoder('SAGE', x.shape[1], C, hp), (lambda m, x=x: m(x, agg_adj(task))), x.shape[1], dict(enc='SAGE', inputs='concat_all_inits')
            out.append((f'fusion_{g}', _own_job(task, f'fusion_{g}', 'own', mk_fus), None))
        for i in inits:
            def mk_abtt(i=i):
                x = I.abtt(task.embs[i].to(DEV), 2)
                return build_encoder('SAGE', x.shape[1], C, hp), (lambda m, x=x: m(x, agg_adj(task))), x.shape[1], dict(init=i, enc='SAGE', inputs='abtt_2pc')
            out.append((f'abtt2_{i}', _own_job(task, f'abtt2_{i}', 'own', mk_abtt), None))
    elif axis == 'objective':
        def ncl_group():
            lam = 1.0
            seed = member_seed(task, 'ncl')
            set_all_seeds(seed)
            ei_ = agg_adj(task)
            xs = [task.embs[i].to(DEV) for i in inits]
            ms = nn.ModuleList(build_encoder('SAGE', x.shape[1], C, hp) for x in xs).to(DEV)
            opt = torch.optim.Adam(ms.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
            tr, va, te = task.masks
            best_v, best, best_sd, bad, t0 = -1, None, None, 0, time.time()
            for ep in range(int(hp['epochs'])):
                ms.train(); opt.zero_grad()
                out_ = [m(x, ei_) for m, x in zip(ms, xs)]
                P = torch.stack([F.softmax(o, 1) for o in out_])
                pb = P.mean(0).detach()
                ce = sum(F.cross_entropy(o[tr], task.y[tr]) for o in out_)
                pen = sum(((p - pb) ** 2).sum(1).mean() for p in P)
                (ce - lam * pen).backward(); opt.step()
                ms.eval()
                with torch.no_grad():
                    out_ = [m(x, ei_) for m, x in zip(ms, xs)]
                    v = acc(I.mean_logits(out_).argmax(1), task.y, va)
                if v > best_v:
                    best_v, best, best_sd, bad = v, [o.detach().float().cpu() for o in out_], _snapshot(ms), 0
                else:
                    bad += 1
                    if bad >= int(hp['early_stop']):
                        break
            res = {}
            for k, i in enumerate(inits):
                sd = {kk[len(f'{k}.'):]: vv for kk, vv in best_sd.items() if kk.startswith(f'{k}.')}
                lg = best[k]
                res[f'ncl_{i}'] = dict(logits=lg, val=acc(lg.argmax(1).to(DEV), task.y, va), test=acc(lg.argmax(1).to(DEV), task.y, te), epochs=ep + 1,
                                       time=time.time() - t0, peak_mb=0.0, state_dict=sd, input_dim=int(xs[k].shape[1]),
                                       recipe=dict(kind='own', init=i, enc='SAGE', objective='negative_correlation', lam=lam, joint_group='ncl'))
            return res
        out.append(('ncl_group', ncl_group, [f'ncl_{i}' for i in inits]))

        for i in inits:
            def mk_dist(i=i):
                if run_dir is None:
                    raise RuntimeError('distillation needs run_dir (teacher = exported init axis)')
                tl = [store.load_member(run_dir, 'init', f'SAGE_{j}', DEV)[0] for j in inits]      # raises if the init axis was not exported yet
                T = F.softmax(I.mean_logits(tl) / 1.0, 1).detach()
                x = task.embs[i].to(DEV)
                model = build_encoder('SAGE', x.shape[1], C, hp)
                tr = task.masks[0]

                def fwd(m, x=x):
                    return m(x, agg_adj(task))
                fwd.distill = T
                return model, fwd, x.shape[1], dict(init=i, enc='SAGE', objective='self_distillation', beta=0.5, tau=1.0, teacher='mean(init axis)')

            def run_dist(i=i, mk=mk_dist, name=f'distill_{i}'):
                model, fwd, din, extra = mk()
                T = fwd.distill
                hp_ = task.hp('SAGE')
                seed = member_seed(task, name)
                set_all_seeds(seed)
                model.to(DEV)
                tr, va, te = task.masks
                opt = torch.optim.Adam(model.parameters(), lr=hp_['lr'], weight_decay=hp_['weight_decay'])
                best_v, best, best_sd, bad, t0 = -1, None, None, 0, time.time()
                for ep in range(1, int(hp_['epochs']) + 1):
                    model.train(); opt.zero_grad()
                    o = fwd(model)
                    loss = F.cross_entropy(o[tr], task.y[tr]) + 0.5 * F.kl_div(F.log_softmax(o, 1), T, reduction='batchmean')
                    loss.backward(); opt.step()
                    model.eval()
                    with torch.no_grad():
                        o = fwd(model)
                        v = acc(o.argmax(1), task.y, va)
                    if v > best_v:
                        best_v, best, best_sd, bad = v, o.detach().float().clone(), _snapshot(model), 0
                    else:
                        bad += 1
                        if bad >= int(hp_['early_stop']):
                            break
                return dict(logits=best.cpu(), val=best_v, test=acc(best.argmax(1), task.y, te), epochs=ep, time=time.time() - t0, peak_mb=0.0,
                            state_dict=best_sd, input_dim=din, recipe=dict(kind='own', **extra))
            out.append((f'distill_{i}', run_dist, None))
    else:
        raise ValueError(axis)
    return out
