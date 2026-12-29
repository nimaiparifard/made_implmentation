"""Terminal progress of every remaining experiment stage (reads the result files).   python made_research\\progress.py   (safe to run in a 2nd terminal at any time)"""
import io
import os
import sys

import pandas as pd

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R2 = os.path.join(ROOT, 'made_research', 'results')
SS = os.path.join(ROOT, 'tags_data_augmentation', 'semi_study', 'results')


def uniq(path, keys, filt=None):
    if not os.path.exists(path):
        return 0
    d = pd.read_csv(path)
    if filt is not None:
        d = d[filt(d)]
    return len(d[keys].drop_duplicates()) if len(d) else 0


def njson(names):
    return sum(os.path.exists(os.path.join(SS, n)) for n in names)


stages = [
    ('1  MAD-E + learnable head (4 datasets)', uniq(os.path.join(R2, 'made_learnable.csv'), ['dataset', 'split_seed', 'rep']), 18),
    ('2a PubMed/WikiCS semi: edge search', uniq(os.path.join(SS, 'edge_search_pubwiki.csv'), ['dataset', 'cfg', 'repeat']), 64),
    ('2b PubMed/WikiCS semi: pseudo-label search', uniq(os.path.join(SS, 'mode_search_pubwiki.csv'), ['dataset', 'cfg', 'repeat']), 32),
    ('2c PubMed/WikiCS semi: GNN hyper-parameter tuning', njson([f'hp_{d}_{a}.json' for d in ('pubmed', 'wikics') for a in ('base', 'augLLM', 'augFull')]), 6),
    ('2d PubMed/WikiCS semi: final study (D1/D2/MAD-E)', uniq(os.path.join(SS, 'semi_v3_pubwiki.csv'), ['dataset', 'arm', 'mode', 'lora_seed', 'repeat']), 12),
]
for ds in ('cora', 'citeseer'):
    f = lambda d, ds=ds: d.dataset == ds
    stages += [
        (f'3a synthetic embeddings {ds}: stage 1 (generator x size x weight)', uniq(os.path.join(SS, 'syn_stage1.csv'), ['key', 'repeat'], f), 72),
        (f'3b synthetic embeddings {ds}: stage 2 (edge rule)', uniq(os.path.join(SS, 'syn_stage2.csv'), ['key', 'repeat'], f), 57),
        (f'3c synthetic embeddings {ds}: stage 3 (D1/D2/MAD-E)', uniq(os.path.join(SS, 'syn_final.csv'), ['generator', 'repeat'], f), 21),
    ]

tot_d = tot_n = 0
print('=' * 86)
print(f'{"stage":62s} {"done":>9s}  progress')
print('-' * 86)
for name, d, n in stages:
    d = min(d, n)
    bar = '#' * int(20 * d / n) + '.' * (20 - int(20 * d / n))
    print(f'{name:62s} {d:>4d}/{n:<4d} [{bar}] {100 * d / n:5.1f}%')
    tot_d += d
    tot_n += n
print('-' * 86)
print(f'{"TOTAL (tasks)":62s} {tot_d:>4d}/{tot_n:<4d} {100 * tot_d / tot_n:5.1f}%   remaining: {tot_n - tot_d}')
print('=' * 86)
