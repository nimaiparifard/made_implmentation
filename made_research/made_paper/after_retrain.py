"""After the extra retries of the CiteSeer orthogonal adapters: if the embedding caches now exist, drop every result row that was computed from the OLD
(collapsed) members of those splits, so that run_paper_checklist recomputes them (B3a -> B4a, B5, B8, multi-LLM ...).

Exit code 0 = caches present (stale rows dropped), 1 = at least one cache is still missing (nothing is dropped; CiteSeer seeds 42/44 cannot be completed).
    python -m made_research.made_paper.after_retrain [--seeds 42 44]
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from paper_checklist import tasks as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='citeseer')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 44])
    a = ap.parse_args()
    have = [s for s in a.seeds if os.path.exists(T.cache_path(T.LLM0, a.dataset, 'orthogonal', 'sup', s))]
    miss = [s for s in a.seeds if s not in have]
    for s in have:
        print(f'{a.dataset} seed {s}: orthogonal embedding cache present')
    for s in miss:
        print(f'{a.dataset} seed {s}: orthogonal embedding cache STILL MISSING (all retries collapsed)')
    # idempotent: a marker remembers for which version of the cache the stale rows were already dropped, so that restarting run_made_finish.bat
    # never deletes rows that were recomputed from the recovered adapters
    mdir = os.path.join(ROOT, 'results', 'run_status', 'made_finish')
    os.makedirs(mdir, exist_ok=True)
    todo = []
    for s in have:
        mk = os.path.join(mdir, f'invalidated_{a.dataset}_{s}.txt')
        stamp = str(os.path.getmtime(T.cache_path(T.LLM0, a.dataset, 'orthogonal', 'sup', s)))
        if os.path.exists(mk) and open(mk).read().strip() == stamp:
            print(f'{a.dataset} seed {s}: stale rows already dropped for this cache version')
        else:
            todo.append((s, mk, stamp))
    if todo:
        T.invalidate([(a.dataset, s) for s, _, _ in todo])
        for s, mk, stamp in todo:
            open(mk, 'w').write(stamp)
    sys.exit(0 if not miss else 1)


if __name__ == '__main__':
    main()
