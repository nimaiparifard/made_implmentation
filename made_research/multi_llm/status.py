"""What is already trained / cached for the multi-LLM study, and what is still missing (the bat files only run the missing units).

python -m made_research.multi_llm.status --proto sup  --summary
python -m made_research.multi_llm.status --proto sup  --todo --llms qwen2.5_1.5B      -> lines  "<kind> <llm> <ds> <seed> <init>"
    kind T = adapter AND cache missing (train, then cache)      kind C = adapter exists, only the cache is missing
python -m made_research.multi_llm.status --models                                    -> which local_models/<llm> folders exist
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from made_research.multi_llm.common import INITS, LLMS, ROOT, SEEDS, cache_file, has_adapter  # noqa: E402


def units(proto, llms, datasets, seeds, inits, order='init'):
    """order 'init': the init is the OUTER loop, so that after the first pass every LLM already has one init everywhere (a usable partial study)."""
    out = []
    for i in inits:
        for ds in datasets:
            for s in seeds:
                for m in llms:
                    out.append((m, ds, s, i))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--proto', choices=['sup', 'semi'], default='sup')
    ap.add_argument('--llms', nargs='+', default=LLMS)
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    ap.add_argument('--seeds', nargs='+', type=int, default=None)
    ap.add_argument('--inits', nargs='+', default=INITS)
    ap.add_argument('--todo', action='store_true')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--models', action='store_true')
    a = ap.parse_args()
    if a.models:
        for m in LLMS:
            d = os.path.join(ROOT, 'local_models', m)
            ok = os.path.isdir(d) and any(f.endswith(('.safetensors', '.bin')) for f in os.listdir(d))
            print(f'{m:16s} {"present" if ok else "MISSING (python -m made_research.multi_llm.prepare_models)"}')
        sys.exit()
    seeds = a.seeds or SEEDS[a.proto]
    todo, tot = [], {}
    for m, ds, s, i in units(a.proto, a.llms, a.datasets, seeds, a.inits):
        done = os.path.exists(cache_file(m, ds, i, a.proto, s))
        k = (m, ds)
        t = tot.setdefault(k, [0, 0])
        t[1] += 1
        t[0] += int(done)
        if not done:
            todo.append(('C' if has_adapter(m, ds, i, a.proto, s) else 'T', m, ds, s, i))
    if a.todo:
        for r in todo:
            print(*r)
    else:
        print(f'protocol {a.proto}: cached embeddings per (llm, dataset), seeds {seeds}, inits {a.inits}')
        for (m, ds), (d, n) in sorted(tot.items()):
            print(f'  {m:16s} {ds:9s} {d:3d}/{n:3d}  ' + ('done' if d == n else f'{n - d} missing'))
        print(f'  total missing: {len(todo)}  (T = needs training: {sum(r[0] == "T" for r in todo)}, C = needs only caching: {sum(r[0] == "C" for r in todo)})')
