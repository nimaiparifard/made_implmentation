"""Bagging ideas on top of the saved members (every random draw is seeded; learning only on the validation nodes, hyper-parameters by cross-validation):
  subspace_mean    B random member subsets (fraction f), soft vote in every bag, average of the bags (random-subspace ensemble)
  bagged_topk      B bags; a bag = bootstrap sample of the fit nodes + random member subset; it keeps its k most accurate members on its bootstrap sample
                   (bagged ensemble selection), soft vote; average of the bags
  bagged_stacking  B bootstrap samples of the fit nodes, logistic regression on the axis-mean features in each, average of the bags' probabilities
    python -m made_research.ensemble_study.bagging"""
import itertools
import warnings

import numpy as np
import torch

from made_research.ensemble_study.base import cv_select, run_methods
from made_research.ensemble_study.stacking import features

warnings.filterwarnings('ignore')
B = 40


def fit_subspace(ctx):
    def fit(hp, idx):
        g = torch.Generator().manual_seed(0)
        k = max(2, int(round(hp['f'] * ctx.M)))
        pm = torch.zeros(ctx.N, ctx.C)
        for _ in range(B):
            ix = torch.randperm(ctx.M, generator=g)[:k]
            pm += ctx.P[ix].mean(0)
        pm /= B
        return lambda i: pm[i]
    return fit, [dict(f=f) for f in (0.1, 0.25, 0.5)]


def fit_bagged_topk(ctx):
    def fit(hp, idx):
        g = torch.Generator().manual_seed(0)
        k = max(2, int(round(hp['f'] * ctx.M)))
        pm = torch.zeros(ctx.N, ctx.C)
        for _ in range(B):
            boot = idx[torch.randint(len(idx), (len(idx),), generator=g)]
            sub = torch.randperm(ctx.M, generator=g)[:k]
            a = (ctx.P[sub][:, boot].argmax(2) == ctx.y[boot][None]).float().mean(1)
            top = sub[a.argsort(descending=True)[:hp['k']]]
            pm += ctx.P[top].mean(0)
        pm /= B
        return lambda i: pm[i]
    return fit, [dict(f=f, k=k) for f, k in itertools.product((0.3, 0.6), (3, 6, 12))]


def fit_bagged_stacking(ctx):
    from sklearn.linear_model import LogisticRegression
    X = features(ctx, 'axes+mean').numpy()
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    y = ctx.y.numpy()

    def fit(hp, idx):
        rng = np.random.default_rng(0)
        ii = idx.numpy()
        ms = []
        for _ in range(20):
            b = rng.choice(ii, size=len(ii), replace=True)
            ms.append(LogisticRegression(C=hp['C'], max_iter=200).fit(X[b], y[b]))

        def pred(i):
            pr = np.full((len(i), ctx.C), 1e-9)
            for m in ms:
                pr[:, m.classes_] += m.predict_proba(X[i.numpy()]) / len(ms)
            return torch.as_tensor(pr, dtype=torch.float32)
        return pred
    return fit, [dict(C=c) for c in (0.01, 0.1, 1.0)]


def build(ctx):
    for name, mk in (('subspace_mean', fit_subspace), ('bagged_topk', fit_bagged_topk), ('bagged_stacking', fit_bagged_stacking)):
        def job(mk=mk):
            fit, grid = mk(ctx)
            hp, cv, prob = cv_select(ctx, grid, fit)
            return cv, prob, ctx.M, hp, {}
        yield name, job


if __name__ == '__main__':
    run_methods('bagging', build)
