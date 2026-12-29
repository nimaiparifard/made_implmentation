"""Diversity regression, step 2: does the DIVERSITY of a sub-ensemble explain its gain over its own members, once member quality and size are controlled?

gain = (accuracy of the logit-mean ensemble of the subset) - (mean single-member accuracy of the subset), measured on the VALIDATION nodes (primary).
Models (OLS, group fixed effects = every (dataset, seed) run has its own intercept; predictors standardised, so a coefficient is the change of the gain
in accuracy POINTS per +1 SD of the predictor):
  A   gain ~ D
  B   gain ~ D + quality + size                     <- main model:  is diversity informative beyond quality and size?
  C   gain ~ Q + quality + size
  E0  gain ~ quality + size + axis shares           axis shares (baseline axis = init): which axes bring gain
  E1  gain ~ quality + size + axis shares + D       axis shares AFTER adding D: if the axis coefficients shrink, the axis acts THROUGH diversity
Uncertainty: cluster bootstrap over the (dataset, seed) runs (the subsets of one run overlap, so they are not independent), 2000 resamples, 95% interval.
With few runs (8) the interval is rough - the number of runs with the same sign is printed next to it.
Out-of-run check: fit model B on the VALIDATION gain of all other runs, predict the TEST gain of the held-out run (R^2 and Spearman).
Test-side fit (`side=test`): the same models with all quantities on the test nodes - descriptive confirmation only, never used to choose anything.

    python -m made_research.diversity_regression.regress [--csv path]
Output: made_research/results/diversity_regression.csv (coefficients), diversity_regression_loo.csv (out-of-run check), diversity_regression_fixed_k.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, 'made_research', 'results')
AXES = ['init', 'encoder', 'view', 'propagation', 'input', 'objective']
B = 2000


def prep(d, side):
    d = d.copy()
    d['run'] = d.dataset + '_' + d.seed.astype(str)
    d['gain'] = d[f'ens_{side}'] - d[f'acc_mem_{side}']
    d['D'] = d[f'D_{side}']
    d['Q'] = d[f'Q_{side}']
    d['quality'] = d[f'acc_mem_{side}']
    d['size'] = np.log(d.k)
    return d


def design(d, terms):
    X = d[terms].astype(float).copy()
    return X


def fixed_effects(d, terms, y='gain'):
    """within-run demeaned X and y; X standardised by the pooled within-run SD"""
    g = d.groupby('run')
    X = d[terms].astype(float) - g[terms].transform('mean')
    Y = d[y].astype(float) - g[y].transform('mean')
    sd = X.std(ddof=0).replace(0, 1.0)
    return (X / sd), Y, sd


def ols_cluster(d, terms, name, side, rng, y='gain'):
    X, Y, _ = fixed_effects(d, terms, y)
    runs = d.run.values
    ur = sorted(set(runs))
    XtX = {r: X.values[runs == r].T @ X.values[runs == r] for r in ur}
    Xty = {r: X.values[runs == r].T @ Y.values[runs == r] for r in ur}
    yy = {r: float((Y.values[runs == r] ** 2).sum()) for r in ur}
    n = {r: int((runs == r).sum()) for r in ur}

    def fit(sel):
        a = sum(XtX[r] for r in sel)
        b = sum(Xty[r] for r in sel)
        beta = np.linalg.solve(a + 1e-9 * np.eye(len(terms)), b)
        r2 = 1 - (sum(yy[r] for r in sel) - 2 * beta @ b + beta @ a @ beta) / sum(yy[r] for r in sel)
        return beta, r2

    beta, r2 = fit(ur)
    bs = []
    for _ in range(B):
        bs.append(fit([ur[i] for i in rng.integers(0, len(ur), len(ur))]))
    bb = np.array([b for b, _ in bs])
    lo, hi = np.percentile(bb, [2.5, 97.5], axis=0)
    # per-run sign consistency
    per = []
    for r in ur:
        try:
            per.append(np.linalg.solve(XtX[r] + 1e-9 * np.eye(len(terms)), Xty[r]))
        except np.linalg.LinAlgError:
            per.append(np.full(len(terms), np.nan))
    per = np.array(per)
    rows = []
    for j, t in enumerate(terms):
        same = int((np.sign(per[:, j]) == np.sign(beta[j])).sum())
        rows.append(dict(side=side, model=name, term=t, coef=beta[j], ci_lo=lo[j], ci_hi=hi[j], same_sign_runs=same, n_runs=len(ur), r2=r2, n=sum(n.values())))
    return rows


def loo(d):
    """fit model B on the validation gain of the other runs, predict the TEST gain of the held-out run"""
    v, t = prep(d, 'val'), prep(d, 'test')
    terms = ['D', 'quality', 'size']
    rows = []
    for r in sorted(v.run.unique()):
        tr = v[v.run != r]
        Xtr, Ytr, sd = fixed_effects(tr, terms)
        beta = np.linalg.lstsq(Xtr.values, Ytr.values, rcond=None)[0]
        te = t[t.run == r]
        X = (te[terms].astype(float) - te[terms].astype(float).mean()) / sd
        pred = X.values @ beta
        y = (te.gain - te.gain.mean()).values
        r2 = 1 - ((y - pred) ** 2).sum() / (y ** 2).sum()
        rows.append(dict(run=r, r2_out=r2, spearman=stats.spearmanr(pred, y)[0], coef_D=beta[0]))
    return pd.DataFrame(rows)


def fixed_k(d, side, rng):
    """model B inside narrow size bins (removes the size confound entirely)"""
    d = prep(d, side)
    rows = []
    for lo, hi in ((2, 4), (5, 9), (10, 19), (20, 30)):
        s = d[(d.k >= lo) & (d.k <= hi)]
        if s.run.nunique() < 3 or len(s) < 100:
            continue
        for r in ols_cluster(s, ['D', 'quality', 'size'], f'B (k in {lo}..{hi})', side, rng):
            rows.append(r)
    return rows


def main(csv, suffix=''):
    d = pd.read_csv(csv)
    rng = np.random.default_rng(0)
    rng2 = np.random.default_rng(1)
    rows = []
    for side in ('val', 'test'):
        p = prep(d, side)
        ax = [f'frac_{a}' for a in AXES[1:]]
        rows += ols_cluster(p, ['D'], 'A  gain~D', side, rng)
        rows += ols_cluster(p, ['D', 'quality', 'size'], 'B  gain~D+quality+size', side, rng)
        rows += ols_cluster(p, ['Q', 'quality', 'size'], 'C  gain~Q+quality+size', side, rng)
        # baseline without diversity -> Delta R^2 of D;  and the ensemble ACCURACY as the outcome (the gain contains -quality, so its R^2 is partly algebraic;
        # with quality as a predictor the coefficient of D is identical for both outcomes)
        # (own random generator, so the bootstrap intervals of the other models stay exactly as before)
        rows += ols_cluster(p, ['quality', 'size'], 'B0 gain~quality+size', side, rng2)
        p['ens'] = d[f'ens_{side}'].values
        rows += ols_cluster(p, ['quality', 'size'], 'B0ens ens~quality+size', side, rng2, y='ens')
        rows += ols_cluster(p, ['D', 'quality', 'size'], 'Bens ens~D+quality+size', side, rng2, y='ens')
        rows += ols_cluster(p, ['quality', 'size'] + ax, 'E0 gain~quality+size+axes', side, rng)
        rows += ols_cluster(p, ['quality', 'size'] + ax + ['D'], 'E1 gain~quality+size+axes+D', side, rng)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RES, 'diversity_regression' + suffix + '.csv'), index=False)
    lo = loo(d)
    lo.to_csv(os.path.join(RES, 'diversity_regression_loo' + suffix + '.csv'), index=False)
    fk = pd.DataFrame(fixed_k(d, 'val', rng))
    fk.to_csv(os.path.join(RES, 'diversity_regression_fixed_k' + suffix + '.csv'), index=False)

    pd.set_option('display.width', 200)
    print(f'subsets: {len(d)}   runs: {d.groupby(["dataset", "seed"]).ngroups}')
    v = prep(d, 'val')
    print('\nraw within-run Spearman of the validation gain with D and with Q (mean over runs):')
    print(f'  D: {np.nanmean([stats.spearmanr(g.D, g.gain)[0] for _, g in v.groupby("run")]):+.3f}   '
          f'Q: {np.nanmean([stats.spearmanr(g.Q, g.gain)[0] for _, g in v.groupby("run")]):+.3f}   '
          f'quality: {np.nanmean([stats.spearmanr(g.quality, g.gain)[0] for _, g in v.groupby("run")]):+.3f}')
    for side in ('val', 'test'):
        print(f'\n===== side = {side} (coefficient = accuracy points of gain per +1 SD; 95% cluster-bootstrap interval) =====')
        print(out[out.side == side][['model', 'term', 'coef', 'ci_lo', 'ci_hi', 'same_sign_runs', 'n_runs', 'r2']].round(3).to_string(index=False))
    print('\n===== out-of-run: fit on the validation gain of the other runs, predict the TEST gain of the held-out run =====')
    print(lo.round(3).to_string(index=False))
    print(f'mean R2_out {lo.r2_out.mean():.3f}   mean Spearman {lo.spearman.mean():.3f}')
    print('\n===== model B inside narrow size bins (validation side) =====')
    if len(fk):
        print(fk[fk.term == 'D'][['model', 'coef', 'ci_lo', 'ci_hi', 'same_sign_runs', 'n_runs', 'r2']].round(3).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--csv', default=os.path.join(RES, 'diversity_regression_subsets.csv'))
    ap.add_argument('--suffix', default='')
    a = ap.parse_args()
    main(a.csv, a.suffix)
