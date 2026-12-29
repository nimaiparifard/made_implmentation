"""Turn the staged semi-supervised results (made_staged_results.csv, protocol 'semi-<slug>[-lora<s>]') into rows of the study's result file
tags_data_augmentation/semi_study/results/semi_v3{TAG}.csv (same columns / method names as run_semi_v3.py), so that progress.py and the report tables work unchanged.
Already finished combinations are replaced, everything else in the file is kept.
    python -m made_research.made_staged.semi_collect --datasets pubmed wikics --tag _pubwiki --small 1
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from made_research.made_staged import semi_cfg, store  # noqa: E402

RES = os.path.join(ROOT, 'made_research', 'results', 'made_staged_results.csv')
NAMES = {('init', 'uniform'): 'D1 uniform', ('init', 'uniform_screened'): 'D1 uniform (screened)', ('init', 'learnable'): 'D1 learnable',
         ('d2', 'uniform'): 'D2 uniform (S2+S4)', ('d2', 'uniform_screened'): 'D2 uniform (screened)', ('d2', 'learnable'): 'D2 learnable (S2+S4)',
         ('all', 'uniform'): 'MAD-E uniform (68-member library)', ('all', 'uniform_screened'): 'MAD-E (screened)'}


def collect(datasets, tag, small, llm='llama_3.2_1B', root=store.ROOT_DEFAULT):
    if not os.path.exists(RES):
        print('no made_staged_results.csv yet')
        return
    r = pd.read_csv(RES)
    r = r[r.protocol.astype(str).str.startswith('semi-') & (r.llm == llm)]
    path = os.path.join(semi_cfg.OUT, f'semi_v3{tag}.csv')
    cur = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    new = []
    for ds in datasets:
        cfg = semi_cfg.configs(ds, tag, small)
        for (proto, rep), g in r[r.dataset == ds].groupby(['protocol', 'rep']):
            body = proto[len('semi-'):]
            slug, _, ls_s = body.partition('-lora')
            if slug not in cfg or not ((g.subset == 'all') & (g['head'] == 'uniform_screened')).any():
                continue
            ls = int(ls_s) if ls_s else None
            c = cfg[slug]
            seed = ls if ls is not None else 0
            run = store.run_dir(ds, llm, proto, seed, int(rep), root)
            meta = torch.load(os.path.join(run, 'task_meta.pt'), map_location='cpu', weights_only=False)
            base = dict(dataset=ds, arm=c['arm'], variant=(c['kw'].get('variant') or 'full') if c['arm'] != 'base' else 'none', repeat=int(rep), n_nodes=meta['n'],
                        n_train=int(meta['masks'][0].sum()))
            tail = dict(mode=c['label'], lora_seed=-1 if ls is None else ls, n_aug_kept=meta['n_aug_kept'])
            for (sub, head), method in NAMES.items():
                x = g[(g.subset == sub) & (g['head'] == head)]
                if not len(x):
                    continue
                x = x.iloc[-1]
                row = dict(base, method=method, val=x.val, test=x.test, f1=x.f1)
                if head == 'uniform_screened':
                    tot = g[(g.subset == sub) & (g['head'] == 'uniform')]
                    row.update(n_kept=float(x.n_members), n_total=float(tot.iloc[-1].n_members) if len(tot) else np.nan)
                new.append({**row, **tail})
            tests = [store.load_member(run, 'init', m)[1]['test'] for m in store.list_members(run, ['init']).get('init', [])]
            if tests:
                new.append({**base, 'method': 'mean single SAGE member', 'val': np.nan, 'test': float(np.mean(tests)), 'f1': np.nan, **tail})
    if not new:
        print('nothing to collect yet')
        return
    df = pd.DataFrame(new)
    if len(cur):
        key = ['dataset', 'arm', 'mode', 'lora_seed', 'repeat']
        k = df[key].drop_duplicates().assign(_x=1)
        cur = cur.merge(k, on=key, how='left')
        cur = cur[cur['_x'].isna()].drop(columns='_x')
    out = pd.concat([cur, df], ignore_index=True)
    out.to_csv(path, index=False)
    print(f'[OK] {len(df)} row(s) from {df.groupby(["dataset", "arm", "mode", "repeat"]).ngroups} combination(s) -> {path}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['pubmed', 'wikics'])
    ap.add_argument('--tag', default='_pubwiki')
    ap.add_argument('--small', type=int, default=1)
    ap.add_argument('--llm', default='llama_3.2_1B')
    a = ap.parse_args()
    collect(a.datasets, a.tag, bool(a.small), a.llm)
