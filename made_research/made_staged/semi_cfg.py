"""Semi-supervised configurations of the staged MAD-E pipeline (arms of the augmentation study), identical to the ones of
tags_data_augmentation/semi_study/run_semi_v3.py (all choices come from the VALIDATION-selected json files of the study):

  slug              arm      what
  base              base     plain semi-supervised LoRA embeddings, original graph
  augLLM            augLLM   LoRA fine-tuned on base + augmented nodes (raw texts), original graph
  augFull-plain     augFull  + augmented nodes in the graph (selected edge rule), first study's handling   (only when SMALL=0)
  augFull-selected  augFull  + augmented nodes in the graph, validation-selected pseudo-label handling

    python -m made_research.made_staged.semi_cfg --todo --datasets pubmed wikics --tag _pubwiki --small 1 --reps 2     # what is still missing
"""
import argparse
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, 'tags_data_augmentation', 'semi_study', 'results')
VARIANT = 'curated_raw'


def configs(ds, tag='', small=True):
    """slug -> dict(label=<value of the 'mode' column of semi_v3*.csv>, arm=..., kw=<SemiTask kwargs>)"""
    edge = json.load(open(os.path.join(OUT, f'edge_selection{tag}.json')))
    mode = json.load(open(os.path.join(OUT, f'mode_selection{tag}.json')))
    hp = {arm: os.path.join(OUT, f'hp_{ds}_{arm}.json') for arm in ('base', 'augLLM', 'augFull')}
    ek = {k: edge[ds][k] for k in ('edge_rule', 'cos_thr', 'ep_thr', 'top_k')}
    mk = {k: mode[ds][k] for k in ('mode', 'conf_min', 'gamma', 'aug_lambda')}
    c = {'base': dict(label='none', arm='base', kw=dict(arm='base', variant='', hp_file=hp['base'])),
         'augLLM': dict(label='plain', arm='augLLM', kw=dict(arm='augLLM', variant=VARIANT, hp_file=hp['augLLM']))}
    if not small:
        c['augFull-plain'] = dict(label='plain', arm='augFull', kw=dict(arm='augFull', variant=VARIANT, mode='plain', hp_file=hp['augFull'], **ek))
    c['augFull-selected'] = dict(label=mk['mode'] + ' (selected)', arm='augFull', kw=dict(arm='augFull', variant=VARIANT, hp_file=hp['augFull'], **ek, **mk))
    return c


def proto_name(slug, lora_seed=None):
    """protocol field of the run directory / result rows"""
    return f'semi-{slug}' + (f'-lora{lora_seed}' if lora_seed is not None else '')


def parse_lora(s):
    return None if s in (None, '', 'none', 'None', '-1') else int(s)


def todo(datasets, tag, small, reps, lora_seeds):
    """(dataset, slug, rep, lora_seed) combinations whose final row ('MAD-E (screened)') is not yet in semi_v3{tag}.csv"""
    path = os.path.join(OUT, f'semi_v3{tag}.csv')
    done = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    out = []
    for ds in datasets:
        cfg = configs(ds, tag, small)
        for ls_s in lora_seeds:
            ls = parse_lora(ls_s)
            if ls is not None and ds not in ('citeseer', 'cora'):
                continue
            for slug, c in cfg.items():
                for r in range(reps):
                    lid = -1 if ls is None else ls
                    if len(done) and ((done.dataset == ds) & (done.arm == c['arm']) & (done['mode'] == c['label']) & (done.lora_seed == lid) & (done.repeat == r)
                                      & (done.method == 'MAD-E (screened)')).any():
                        continue
                    out.append((ds, slug, r, ls_s))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--todo', action='store_true')
    ap.add_argument('--datasets', nargs='+', default=['pubmed', 'wikics'])
    ap.add_argument('--tag', default='_pubwiki')
    ap.add_argument('--small', type=int, default=1)
    ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--lora_seeds', nargs='+', default=['none'])
    a = ap.parse_args()
    for ds, slug, r, ls in todo(a.datasets, a.tag, bool(a.small), a.reps, a.lora_seeds):
        print(ds, slug, r, ls)
