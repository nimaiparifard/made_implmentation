"""Boosting / forward-selection ideas (members are the weak learners; learning on the validation nodes only, hyper-parameters by cross-validation):
  caruana   greedy forward selection WITH replacement (Caruana et al. 2004): start from the best member, repeatedly add the member that lowers the NLL of the mean
            probability most; optional bagging of the selection (bootstrap samples of the fit nodes)
  samme     AdaBoost (SAMME) with members as weak classifiers: re-weight the nodes after every round, pick the member with the lowest weighted error
    python -m made_research.ensemble_study.boosting"""
import itertools
import math

import torch

from made_research.ensemble_study.base import cv_select, run_methods


def _nll(p, y):
    return -torch.log(p[torch.arange(len(y)), y].clamp(min=1e-9)).mean()


def fit_caruana(ctx):
    def select(idx, steps):
        P, y = ctx.P[:, idx], ctx.y[idx]
        counts = torch.zeros(ctx.M)
        acc_p = torch.zeros(len(idx), ctx.C)
        for t in range(steps):
            cand = (acc_p[None] + P) / (t + 1)                   # [M,n,C] mean if member m is added
            loss = -torch.log(cand[:, torch.arange(len(idx)), y].clamp(min=1e-9)).mean(1)
            m = int(loss.argmin())
            counts[m] += 1
            acc_p += P[m]
        return counts

    def fit(hp, idx):
        g = torch.Generator().manual_seed(0)
        counts = torch.zeros(ctx.M)
        for _ in range(hp['bags']):
            sub = idx if hp['bags'] == 1 else idx[torch.randint(len(idx), (len(idx),), generator=g)]
            counts += select(sub, hp['steps'])
        w = counts / counts.sum()
        pm = torch.einsum('m,mnc->nc', w, ctx.P)
        return lambda i: pm[i]
    return fit, [dict(steps=s, bags=b) for s, b in itertools.product((5, 10, 20, 40), (1, 8))]


def fit_samme(ctx):
    H = ctx.P.argmax(2)                                           # [M,N] hard predictions

    def fit(hp, idx):
        y = ctx.y[idx]
        Hi = H[:, idx]
        w = torch.ones(len(idx)) / len(idx)
        score = torch.zeros(ctx.N, ctx.C)
        for _ in range(hp['rounds']):
            err = ((Hi != y[None]).float() * w[None]).sum(1)      # [M] weighted error
            m = int(err.argmin())
            e = float(err[m].clamp(min=1e-6))
            if e >= 1 - 1.0 / ctx.C:
                break
            alpha = hp['lr'] * (math.log((1 - e) / e) + math.log(ctx.C - 1))
            score += alpha * torch.nn.functional.one_hot(H[m], ctx.C).float()
            w = w * torch.exp(alpha * (Hi[m] != y).float())
            w = w / w.sum()
        score = score + 1e-3 * ctx.P.mean(0)                      # ties -> soft vote
        return lambda i: score[i] / score[i].sum(1, keepdim=True)
    return fit, [dict(rounds=r, lr=l) for r, l in itertools.product((10, 30, 80), (0.5, 1.0))]


def build(ctx):
    for name, mk in (('caruana', fit_caruana), ('samme', fit_samme)):
        def job(mk=mk):
            fit, grid = mk(ctx)
            hp, cv, prob = cv_select(ctx, grid, fit)
            return cv, prob, ctx.M, hp, {}
        yield name, job


if __name__ == '__main__':
    run_methods('boosting', build)
