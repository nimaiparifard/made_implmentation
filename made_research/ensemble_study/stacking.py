"""Stacking: a meta-learner takes the members' outputs as input features and learns how to combine them (trained on the validation nodes only).
features
  members      log-probabilities of all members, concatenated                       (M*C features)
  axes         mean probability of every diversity axis                              (6*C features)
  axes+mean    axes + the overall mean probability                                   (7*C features)
meta-learners: multinomial logistic regression (C by cross-validation), LightGBM with small trees (tree count by cross-validation)
    python -m made_research.ensemble_study.stacking"""
import itertools
import warnings

import numpy as np
import torch

from made_research.ensemble_study.base import cv_select, run_methods

warnings.filterwarnings('ignore')


def features(ctx, kind):
    if kind == 'members':
        return torch.log(ctx.P.clamp(min=1e-6)).permute(1, 0, 2).reshape(ctx.N, -1)
    am = ctx.axis_mean()
    f = am.permute(1, 0, 2).reshape(ctx.N, -1)
    if kind == 'axes+mean':
        f = torch.cat([f, ctx.P.mean(0)], 1)
    return f


def fit_lr(ctx, kind):
    from sklearn.linear_model import LogisticRegression
    X = features(ctx, kind).numpy()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    X = (X - mu) / sd
    y = ctx.y.numpy()

    def fit(hp, idx):
        m = LogisticRegression(C=hp['C'], max_iter=300)
        m.fit(X[idx.numpy()], y[idx.numpy()])
        cls = m.classes_

        def pred(i):
            pr = np.full((len(i), ctx.C), 1e-9)
            pr[:, cls] = m.predict_proba(X[i.numpy()])
            return torch.as_tensor(pr, dtype=torch.float32)
        return pred
    return fit, [dict(C=c) for c in (0.001, 0.01, 0.1, 1.0)]


def fit_lgbm(ctx, kind='axes+mean'):
    import lightgbm as lgb
    X = features(ctx, kind).numpy()
    y = ctx.y.numpy()

    def fit(hp, idx):
        m = lgb.LGBMClassifier(n_estimators=hp['trees'], learning_rate=0.05, num_leaves=hp['leaves'], min_child_samples=10, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4, random_state=0)
        m.fit(X[idx.numpy()], y[idx.numpy()])
        cls = m.classes_

        def pred(i):
            pr = np.full((len(i), ctx.C), 1e-9)
            pr[:, cls] = m.predict_proba(X[i.numpy()])
            return torch.as_tensor(pr, dtype=torch.float32)
        return pred
    return fit, [dict(trees=t, leaves=l) for t, l in itertools.product((50, 150), (3, 6))]


def build(ctx):
    for kind in ('axes', 'axes+mean', 'members'):
        def job(kind=kind):
            fit, grid = fit_lr(ctx, kind)
            hp, cv, prob = cv_select(ctx, grid, fit)
            return cv, prob, ctx.M, hp, {}
        yield f'logreg/{kind}', job

    def job_gbm():
        fit, grid = fit_lgbm(ctx)
        hp, cv, prob = cv_select(ctx, grid, fit)
        return cv, prob, ctx.M, hp, {}
    yield 'lightgbm/axes+mean', job_gbm


if __name__ == '__main__':
    run_methods('stacking', build)
