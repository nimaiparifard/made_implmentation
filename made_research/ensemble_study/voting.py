"""Voting: hard voting, soft voting (mean probability) and the project's logit mean, over different member sets.  No learning -> no cross-validation needed;
member selection (screening, top-k) uses only validation accuracy.
    python -m made_research.ensemble_study.voting --datasets cora citeseer --seeds 42 43 44 45"""
import torch
import torch.nn.functional as F

from made_research.ensemble_study.base import run_methods

MARGIN = 5.0


def build(ctx):
    va = ctx.member_acc(ctx.idx_va)                              # [M] validation accuracy of every member
    sets = {'all': list(range(ctx.M)), 'init': ctx.axis_index['init']}
    for name in ('all', 'init'):
        ix = sets[name]
        keep = [i for i in ix if va[i] >= va[ix].max() - MARGIN]
        sets[name + '_screened'] = keep

    def logit_mean(ix):
        return ctx.L[ix].mean(0)

    def soft(ix):
        return ctx.P[ix].mean(0)

    def hard(ix):
        votes = F.one_hot(ctx.P[ix].argmax(2), ctx.C).float().sum(0)
        return votes + 1e-3 * ctx.P[ix].mean(0)                  # ties broken by the soft vote

    rules = {'logit_mean': logit_mean, 'soft': soft, 'hard': hard}
    for rname, fn in rules.items():
        for sname, ix in sets.items():
            yield f'{rname}/{sname}', (lambda fn=fn, ix=ix: (ctx.val_acc(fn(ix)), fn(ix), len(ix), {}, {}))

    def axis_balanced():
        pm = ctx.axis_mean().mean(0)
        return ctx.val_acc(pm), pm, ctx.M, {}, {}
    yield 'soft/axis_balanced', axis_balanced                    # every axis gets the same total weight, whatever its size

    def topk():
        best = None
        for k in (5, 10, 20, 34):
            ix = va.argsort(descending=True)[:k].tolist()
            p = soft(ix)
            v = ctx.val_acc(p)
            if best is None or v > best[0]:
                best = (v, p, k)
        return best[0], best[1], best[2], {'k': best[2]}, {}
    yield 'soft/topk_by_val', topk


if __name__ == '__main__':
    run_methods('voting', build)
