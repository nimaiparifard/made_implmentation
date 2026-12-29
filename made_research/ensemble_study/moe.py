"""Mixture of Experts over the saved MAD-E members:  p_i = sum_e w_e(x_i) * p_e,i   -> a gate decides, PER NODE, which experts speak.
  experts   'member': the 68 saved members          'axis': the 6 axis means (hierarchical MoE: gate over axes, uniform inside an axis)
  gate      linear or one-hidden-layer MLP on a label-free node descriptor x_i:
              'p'      mean ensemble probability, its max and entropy, member disagreement, per-axis disagreement
              'p+nbr'  p + neighbour-mean of the ensemble probability, agreement with the neighbours, log degree  (graph-local context)
  sparse    optional noisy top-k gating (Shazeer et al. 2017) with a load-balancing (importance CV^2) penalty
  prior     w = (1-alpha) * uniform + alpha * gate   (alpha=0.5 keeps half of the plain MAD-E average; the gate starts near uniform)
Trained on the VALIDATION nodes only (the experts' train-node logits are over-fitted); every hyper-parameter by cross-validation inside the validation nodes.
Gate statistics (axis mass, effective number of experts, distinct top experts, accuracy on the most uncertain third of the test nodes) go to the `extra` column.
    python -m made_research.ensemble_study.moe"""
import itertools

import torch
import torch.nn as nn
import torch.nn.functional as F

from made_research.ensemble_study.base import cv_select, run_methods


def node_features(ctx, kind):
    P = ctx.P
    pbar = P.mean(0)
    maxp = pbar.max(1).values[:, None]
    ent = -(pbar * torch.log(pbar.clamp(min=1e-9))).sum(1, keepdim=True)
    top = pbar.argmax(1)
    dis = (P.argmax(2) != top[None]).float().mean(0)[:, None]
    adis = torch.stack([(P[ctx.axis_index[a]].argmax(2) != top[None]).float().mean(0) for a in ctx.axes], 1)
    f = [pbar, maxp, ent, dis, adis]
    if kind == 'p+nbr':
        nb = torch.sparse.mm(ctx.A, pbar)
        f += [nb, (nb * pbar).sum(1, keepdim=True), torch.log1p(ctx.deg)[:, None]]
    X = torch.cat(f, 1)
    return (X - X.mean(0)) / (X.std(0) + 1e-6)


class Gate(nn.Module):
    def __init__(self, d, E, hidden):
        super().__init__()
        self.net = nn.Linear(d, E) if hidden == 0 else nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, E))
        last = self.net if hidden == 0 else self.net[-1]
        nn.init.normal_(last.weight, std=0.01)
        nn.init.zeros_(last.bias)

    def forward(self, x):
        return self.net(x)


def gate_weights(g, topk, training):
    E = g.shape[1]
    if topk is not None and topk < E:
        if training:
            g = g + 0.5 * torch.randn_like(g)
        v, ix = g.topk(topk, 1)
        m = torch.full_like(g, float('-inf')).scatter(1, ix, v)
        return torch.softmax(m, 1)
    return torch.softmax(g, 1)


def mix_weights(w, alpha):
    return (1 - alpha) / w.shape[1] + alpha * w


def cv2(x):
    return x.var() / (x.mean() ** 2 + 1e-9)


def build_moe(ctx, level):
    PE = ctx.P if level == 'member' else ctx.axis_mean()           # experts [E,N,C]
    E = PE.shape[0]
    Xs = {k: node_features(ctx, k) for k in ('p', 'p+nbr')}

    def fit(hp, idx):
        torch.manual_seed(0)
        X = Xs[hp['feat']]
        gate = Gate(X.shape[1], E, hp['hidden'])
        opt = torch.optim.AdamW(gate.parameters(), lr=0.03, weight_decay=hp['wd'])
        Xi, Pi, yi = X[idx], PE[:, idx], ctx.y[idx]
        beta = 0.01 if hp['topk'] is not None else 0.0
        for _ in range(hp['epochs']):
            gate.train()
            opt.zero_grad()
            w = gate_weights(gate(Xi), hp['topk'], True)
            p = torch.einsum('ne,enc->nc', mix_weights(w, hp['alpha']), Pi)
            loss = -torch.log(p[torch.arange(len(idx)), yi].clamp(min=1e-9)).mean() + beta * cv2(w.sum(0))
            loss.backward()
            opt.step()
        gate.eval()

        def weights(i):
            with torch.no_grad():
                return mix_weights(gate_weights(gate(X[i]), hp['topk'], False), hp['alpha'])

        def pred(i):
            return torch.einsum('ne,enc->nc', weights(i), PE[:, i])
        pred.weights = weights
        return pred

    k_sparse = 8 if level == 'member' else 2
    grid = [dict(feat=f, topk=tk, hidden=h, wd=wd, epochs=ep, alpha=a)
            for f, tk, h, (wd, ep), a in itertools.product(('p', 'p+nbr'), (None, k_sparse), (0, 16), ((1e-2, 200), (1e-1, 60)), (0.5, 1.0))]
    return fit, grid


def gate_stats(ctx, level, pred, prob):
    te = ctx.idx_te
    w = pred.weights(te)                                            # [T,E]
    ent = -(w * torch.log(w.clamp(min=1e-9))).sum(1)
    if level == 'member':
        axis_mass = {a: float(w[:, ctx.axis_index[a]].sum(1).mean()) for a in ctx.axes}
        top_axis = [ctx.ax_of[i] for i in w.argmax(1).tolist()]
    else:
        axis_mass = {a: float(w[:, k].mean()) for k, a in enumerate(ctx.axes)}
        top_axis = [ctx.axes[i] for i in w.argmax(1).tolist()]
    top_share = {a: top_axis.count(a) / len(top_axis) for a in ctx.axes}
    pbar = ctx.P.mean(0)
    u = -(pbar * torch.log(pbar.clamp(min=1e-9))).sum(1)[te]
    hard = u >= u.quantile(2 / 3)                                    # most uncertain third of the test nodes
    y = ctx.y[te]
    acc = lambda p: float((p[te].argmax(1) == y)[hard].float().mean() * 100)
    return dict(axis_weight_mass=axis_mass, top_expert_axis_share=top_share, effective_experts=float(torch.exp(ent).mean()),
               distinct_top_experts=int(w.argmax(1).unique().numel()), acc_uncertain_third_moe=acc(prob), acc_uncertain_third_uniform=acc(pbar))


def build(ctx):
    for level in ('member', 'axis'):
        def job(level=level):
            fit, grid = build_moe(ctx, level)
            hp, cv, prob = cv_select(ctx, grid, fit)
            pred = fit(hp, ctx.idx_va)
            return cv, prob, ctx.M, hp, gate_stats(ctx, level, pred, prob)
        yield f'moe_{level}', job


if __name__ == '__main__':
    run_methods('moe', build)
