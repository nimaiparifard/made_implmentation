"""TAPE and STAGE (base LLaMA, frozen) on the PUBLIC semi-supervised split, with a small VALIDATION grid for the GNN hyper-parameters.

Why a grid: gnn_hyperparameters/<ds>_semi_supervised.json was tuned for the fine-tuned DIVERGE embeddings; on the frozen-LLM embeddings of TAPE / STAGE it makes
SAGE and GIN fail on the few-label split (e.g. Cora SAGE 33 %).  So for each (dataset, GNN) a grid of lr x dropout x weight decay is evaluated on the VALIDATION nodes of
two tuning seeds, the best configuration is used for all seeds, and test nodes are only reported.  RevGAT keeps the TAPE-paper settings.

Outputs: results/tape/tape_semi_{results,summary}.csv, results/stage/stage_semi_{results,summary}.csv, results/semi_baselines/hp_selected.json
(the per-GNN columns of the STAGE summary = frozen LLM + GCN / SAGE / GIN / RevGAT; the TAPE summary has the original-text and GPT-text views.)

    python -m made_research.made_paper.semi_baselines [--datasets cora citeseer pubmed wikics] [--seeds 42 43 44 45]
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from STAGE import run_stage_base as RS  # noqa: E402
from TAPE import base_pipeline as bp  # noqa: E402
from TAPE import run_tape_base as RT  # noqa: E402

LLM = 'llama_3.2_1B'
GRID = dict(lr=(0.01, 0.002), dropout=(0.5, 0.8), weight_decay=(5e-4, 5e-3))
TUNE_SEEDS = (42, 43)
TUNED = ('GCN', 'SAGE', 'GIN')
OVR = {}
_orig_cfg = bp.gnn_cfg


def _patched(dataset, gnn, seed, llm, supervised=True):
    cfg = _orig_cfg(dataset, gnn, seed, llm, supervised)
    if not supervised and (dataset, gnn) in OVR:
        for k, v in OVR[(dataset, gnn)].items():
            setattr(cfg, k, v)
        cfg.hp_source = 'semi validation grid'
    return cfg


bp.gnn_cfg = _patched


def _done(summary, dataset, n_seeds):
    """resumable: a (dataset) whose summary already has all seeds is not run again (the CSVs are append-only)"""
    import pandas as pd
    p = os.path.join(ROOT, summary)
    if not os.path.exists(p):
        return False
    d = pd.read_csv(p)
    return bool(((d.dataset_name == dataset) & (d.n_seeds >= n_seeds)).any())


def tune(dataset, emb):
    out = {}
    for gnn in TUNED:
        best, bkey = None, -1.0
        for lr, do, wd in itertools.product(*GRID.values()):
            OVR[(dataset, gnn)] = dict(lr=lr, dropout=do, weight_decay=wd)
            vals = []
            for s in TUNE_SEEDS:
                data = bp.load_split(dataset, s, supervised=False)
                res, _, _ = bp.train_gnn(dataset, emb, gnn, s, LLM, data, supervised=False, label='tune')
                vals.append(res['val_acc'])
            v = float(np.mean(vals))
            if v > bkey:
                best, bkey = dict(lr=lr, dropout=do, weight_decay=wd), v
        OVR[(dataset, gnn)] = best
        out[gnn] = dict(best, val=bkey)
        print(f'### {dataset} {gnn}: selected {best} (validation accuracy {bkey:.2f})', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer', 'pubmed', 'wikics'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    ap.add_argument('--skip_tape', action='store_true')
    a = ap.parse_args()
    os.makedirs(os.path.join(ROOT, 'results', 'semi_baselines'), exist_ok=True)
    hp_path = os.path.join(ROOT, 'results', 'semi_baselines', 'hp_selected.json')
    sel = json.load(open(hp_path)) if os.path.exists(hp_path) else {}
    for ds in a.datasets:
        emb = bp.get_base_embeddings(ds, LLM, 'text')
        if ds not in sel:
            sel[ds] = tune(ds, emb)
            json.dump(sel, open(hp_path, 'w'), indent=1)
        else:
            for gnn, v in sel[ds].items():
                OVR[(ds, gnn)] = {k: v[k] for k in ('lr', 'dropout', 'weight_decay')}
        if not _done('results/stage/stage_semi_summary.csv', ds, len(a.seeds)):
            RS.main(ds, LLM, a.seeds, supervised=False, csv_path='results/stage/stage_semi_results.csv', summary_path='results/stage/stage_semi_summary.csv')
        has_gpt = os.path.exists(os.path.join(ROOT, 'artifacts', 'gpt_4o', f'{ds}.json'))   # TAPE needs the GPT-4o texts of the dataset
        if has_gpt and not a.skip_tape and not _done('results/tape/tape_semi_summary.csv', ds, len(a.seeds)):
            RT.main(ds, LLM, ['GCN'], a.seeds, supervised=False, csv_path='results/tape/tape_semi_results.csv',
                    summary_path='results/tape/tape_semi_summary.csv', preds_dir='results/tape/preds_semi')
    print('done')


if __name__ == '__main__':
    main()
