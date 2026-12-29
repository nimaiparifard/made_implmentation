"""Progress of the paper-readiness tasks run by run_paper_tasks.bat (the older stages are shown by made_research/progress.py).
    python -m made_research.progress_extra"""
import glob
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
CACHE = os.path.join(ROOT, 'artifacts', 'cache')
INITS = ['pissa', 'orthogonal', 'gaussian', 'loftq', 'eva']


def csv(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def nfile(pattern):
    return len(glob.glob(os.path.join(CACHE, pattern)))


def uniq(d, cols, query=None):
    if not len(d):
        return 0
    if query is not None:
        d = d[query(d)]
    return len(d.drop_duplicates(cols)) if len(d) else 0


st = csv(os.path.join(R2, 'made_staged_results.csv'))
ll = csv(os.path.join(R2, 'lowlabel_true.csv'))
v3 = csv(os.path.join(SS, 'semi_v3.csv'))
qs = csv(os.path.join(SS, 'quality_search.csv'))
qsp = csv(os.path.join(SS, 'quality_search_pubwiki.csv'))
qf = csv(os.path.join(SS, 'quality_final.csv'))
qfp = csv(os.path.join(SS, 'quality_final_pubwiki.csv'))
n_ll = sum(nfile(f'llama_3.2_1B_{d}_lowlabel_p{p}_s{s}_init-{i}_pool-mean.pt') for d, ss in (('pubmed', (42, 43, 44)), ('wikics', (42, 43, 44)), ('cora', (45, 46)), ('citeseer', (45, 46)))
           for p in (2, 5) for s in ss for i in INITS)
stages = [
    ('A  Cora LoRA replicas 43/44: base adapter embeddings', sum(nfile(f'llama_3.2_1B_cora_seqcls_lora_init-{i}_pool-mean_seed{s}_split0_semi_supervised.pt') for s in (43, 44) for i in INITS), 10),
    ('A  Cora LoRA replicas 43/44: augmented adapter embeddings', sum(nfile(f'llama_3.2_1B_cora_base_and_augmented_curated_raw_seed{s}_lora_init-{i}_pool-mean.pt') for s in (43, 44) for i in INITS), 10),
    ('B  Cora semi-supervised evaluation of LoRA replicas', uniq(v3, ['arm', 'mode', 'lora_seed', 'repeat'], lambda d: (d.dataset == 'cora') & (d.lora_seed >= 43)), 24),
    ('C  quality filters: search Cora+CiteSeer', uniq(qs, ['dataset', 'cfg', 'repeat']), 54),
    ('C  quality filters: search PubMed+WikiCS', uniq(qsp, ['dataset', 'cfg', 'repeat']), 36),
    ('C  quality filters: final Cora+CiteSeer', uniq(qf, ['dataset', 'mode', 'repeat']), 12),
    ('C  quality filters: final PubMed+WikiCS', uniq(qfp, ['dataset', 'mode', 'repeat']), 8),
    ('D  true low-label: LoRA embeddings (PubMed/WikiCS x3 seeds, Cora/CiteSeer seeds 45,46)', n_ll, 100),
    ('D  true low-label: evaluation (dataset x seed x pct)', uniq(ll, ['dataset', 'seed', 'pct'], lambda d: ((d.dataset.isin(['pubmed', 'wikics'])) | (d.seed >= 45))), 20),
    ('E  MAD-E (staged) + learnable: PubMed/WikiCS GNN repeats 0..4', uniq(st, ['dataset', 'rep'], lambda d: d.dataset.isin(['pubmed', 'wikics']) & (d['head'] == 'learnable')), 10),
]
tot_d = tot_n = 0
print('=' * 100)
print(f'{"task":80s} {"done":>9s}  progress')
print('-' * 100)
for name, d, n in stages:
    d = min(d, n)
    bar = '#' * int(20 * d / n) + '.' * (20 - int(20 * d / n))
    print(f'{name:80s} {d:>4d}/{n:<4d} [{bar}] {100 * d / n:5.1f}%')
    tot_d += d
    tot_n += n
print('-' * 100)
print(f'{"TOTAL (units)":80s} {tot_d:>4d}/{tot_n:<4d} {100 * tot_d / tot_n:5.1f}%')
print('=' * 100)
