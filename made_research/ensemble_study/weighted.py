"""Weighted averaging  y = sum_m w_m * p_m  (sum w = 1).  Three ways to get the weights, all learned on the validation nodes only
(hyper-parameters by cross-validation inside the validation nodes, see base.py):
  acc_softmax   w_m ~ exp(acc_m / T)            (T in percentage points)
  log_odds      w_m ~ max(logit(acc_m) - logit(1/C), 0) ^ power      (AdaBoost-style member weight)
  nll_opt       w = softmax(theta) minimising the validation NLL of the weighted mean, L2 pull towards uniform weights
    python -m made_research.ensemble_study.weighted"""
import itertools

import torch

from made_research.ensemble_study.base import cv_select, run_methods


def _predictor(ctx, w):
    pm = torch.einsum('m,mnc->nc', w, ctx.P)
    return lambda idx: pm[idx]


def fit_acc_softmax(ctx):
    def fit(hp, idx):
        a = ctx.member_acc(idx)
        w = torch.softmax(a / hp['T'], 0)
        return _predictor(ctx, w)
    return fit, [dict(T=t) for t in (0.5, 1.0, 2.0, 5.0, 10.0)]


def fit_log_odds(ctx):
    def fit(hp, idx):
        a = (ctx.member_acc(idx) / 100).clamp(1e-3, 1 - 1e-3)
        s = (torch.log(a / (1 - a)) - torch.log(torch.tensor(1.0 / ctx.C) / (1 - 1.0 / ctx.C)))
        w = s.clamp(min=0) ** hp['power']
        w = w / w.sum() if w.sum() > 0 else torch.ones(ctx.M) / ctx.M
        return _predictor(ctx, w)
    return fit, [dict(power=p) for p in (1, 2, 4)]


def fit_nll_opt(ctx):
    def fit(hp, idx):
        theta = torch.zeros(ctx.M, requires_grad=True)
        opt = torch.optim.Adam([theta], lr=0.05)
        P, y = ctx.P[:, idx], ctx.y[idx]
        u = torch.ones(ctx.M) / ctx.M
        for _ in range(hp['steps']):
            opt.zero_grad()
            w = torch.softmax(theta, 0)
            p = torch.einsum('m,mnc->nc', w, P)
            loss = -torch.log(p[torch.arange(len(idx)), y].clamp(min=1e-9)).mean() + hp['lam'] * ((w - u) ** 2).sum() * ctx.M
            loss.backward()
            opt.step()
        return _predictor(ctx, torch.softmax(theta.detach(), 0))
    return fit, [dict(lam=l, steps=s) for l, s in itertools.product((0.0, 0.1, 1.0, 10.0), (50, 150))]


def build(ctx):
    for name, mk in (('acc_softmax', fit_acc_softmax), ('log_odds', fit_log_odds), ('nll_opt', fit_nll_opt)):
        def job(mk=mk):
            fit, grid = mk(ctx)
            hp, cv, prob = cv_select(ctx, grid, fit)
            return cv, prob, ctx.M, hp, {}
        yield name, job


if __name__ == '__main__':
    run_methods('weighted', build)
