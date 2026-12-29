"""Control: is the gain of ABTT / big pool only a repair of the collapsed 'orthogonal' member?
Compares D1, D1 without val-collapsed members, ABTT(2) pool, ABTT(2) without collapsed members."""
import pandas as pd
from made.core import Task, acc
from made_research import ideas as I

rows = []
for ds in ('cora', 'citeseer'):
    for s in (42, 43, 44, 45):
        t = Task(ds, 'llama_3.2_1B', s)
        D1 = I.d1_members(t)
        ab = I.i4_abtt(t, ds=(2,))[2]
        def vals(L): return [acc(l.argmax(1), t.y, t.masks[1]) for l in L]
        def tests(L): return [acc(l.argmax(1), t.y, t.masks[2]) for l in L]
        def filt(L):
            v = vals(L); m = max(v)
            return [l for l, x in zip(L, v) if x >= m - 10]
        for name, L in (('D1', D1), ('D1 filtered', filt(D1)), ('ABTT2', ab), ('ABTT2 filtered', filt(ab))):
            sc = I.score(t, I.mean_logits(L))
            rows.append(dict(dataset=ds, seed=s, pool=name, n=len(L), val=sc['val'], test=sc['test'], min_member_test=min(tests(L))))
        print(ds, s, flush=True)
d = pd.DataFrame(rows); d.to_csv('made_research/results/control_collapse.csv', index=False)
print(d.groupby('pool')[['n', 'val', 'test', 'min_member_test']].mean().round(2))
print(d.pivot_table(index=['dataset', 'seed'], columns='pool', values='test').round(2))
