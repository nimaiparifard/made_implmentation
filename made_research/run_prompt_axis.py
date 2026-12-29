"""Prompt axis: SAGE members on the prompted embeddings (make_prompt_embeddings.py) added to D1 / to the library, with size-matched
homogeneous controls.   -> results/prompt_axis_<llm>.csv     python -m made_research.run_prompt_axis [--llm llama_3.2_1B]"""
import argparse
import os

import pandas as pd
import torch

from made.core import DEV, Spec, Task, acc, build_pool
from made_research import ideas as I
from made_research.library import build_library
from made_research.make_prompt_embeddings import out_path

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--llm', default='llama_3.2_1B'); a = ap.parse_args()
    rows = []
    for ds in ('cora', 'citeseer'):
        for s in (42, 43, 44, 45):
            t = Task(ds, a.llm, s)
            L, meta = build_library(t)
            ax = [m['axis'] for m in meta]
            D1 = L[[i for i, x in enumerate(ax) if x == 'init']]
            P = {}
            for pr in ('A',):
                mem = []
                for k, init in enumerate(t.inits):
                    e = torch.load(out_path(a.llm, ds, init, s, pr), weights_only=False)['embeddings'].float().to(DEV)
                    mem.append(I.train_sage(t, e, t.seed * 100 + (110 if pr == 'A' else 120) + k))
                P[pr] = torch.stack(mem)
            H, _ = build_pool(t, [Spec(i, 'SAGE', 'orig', gseed=g) for g in range(1, 4) for i in t.inits], verbose=False)
            H = torch.stack(H)
            def rec(name, X):
                sc = I.score(t, X.mean(0))
                mm = sum(acc(x.argmax(1), t.y, t.masks[2]) for x in X) / X.shape[0]
                rows.append(dict(dataset=ds, seed=s, pool=name, n=X.shape[0], val=sc['val'], test=sc['test'], f1=sc['f1'], mean_member=mm))
            rec('D1', D1); rec('prompt A alone', P['A']); 
            rec('D1 + prompt A', torch.cat([D1, P['A']]))
            rec('D1 + 5 homogeneous', torch.cat([D1, H[:5]])); rec('D1 + 10 homogeneous', torch.cat([D1, H[:10]]))
            rec('library', L); rec('library + prompt A', torch.cat([L, P['A']])); rec('library + 10 homogeneous', torch.cat([L, H[:10]]))
            print(ds, s, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f'prompt_axis_{a.llm}.csv'), index=False)
