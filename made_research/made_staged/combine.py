"""
STAGE 2 of the staged MAD-E pipeline: ensemble the logits saved by export_axis.py.  Nothing but logits (+ labels / masks) is loaded: no embedding, no GNN.

Subsets of the exported members that are evaluated (all heads on the SAME logits):
  all            every exported member (= MAD-E)          init  = DIVERGE-1 (init axis only)
  axis:<a>       one axis alone                            minus:<a> = all members except axis <a>
Heads:  uniform (mean of logits) | uniform_screened (members whose val acc is within --margin of the best member) | learnable (DIVERGE learnable head,
hyper-parameters tuned on VALIDATION) | learnable_screened.   The learnable head is run for --learnable_subsets only (it is the expensive part).

    python -m made_research.made_staged.combine --dataset_name cora --seed 42 [--heads uniform,learnable]
"""
import argparse
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from made.core import DEV, acc, macro_f1
from made_research.made_staged import store

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_CSV = os.path.join(ROOT, 'made_research', 'results', 'made_staged_results.csv')


class Targets:
    """labels + split masks (+ the identifiers the ensemble tuner needs); no embeddings are loaded."""

    def __init__(self, dataset, llm, seed, protocol, run_dir=None):
        if protocol.startswith('semi'):                                 # labels / masks (incl. augmented nodes) saved by export_axis.py
            from types import SimpleNamespace
            m = torch.load(os.path.join(run_dir, 'task_meta.pt'), map_location='cpu', weights_only=False)
            self.dataset, self.llm, self.seed, self.protocol, self.C = dataset, llm, seed, protocol, m['C']
            self.y = m['y'].to(DEV)
            self.masks = tuple(x.to(DEV) for x in m['masks'])
            self.n, self.n_base, self.n_aug_kept = m['n'], m['n_base'], m['n_aug_kept']
            self.aug_dataset = SimpleNamespace(train_mask=self.masks[0], val_mask=self.masks[1], test_mask=self.masks[2], y=self.y)
            return
        from common import load_graph_dataset_for_tape
        data, C, _ = load_graph_dataset_for_tape(dataset, 'cpu', re_split=1 if protocol == 'supervised' else 0, path_prefix=ROOT, seed=seed)
        self.dataset, self.llm, self.seed, self.protocol, self.C = dataset, llm, seed, protocol, C
        self.y = data.y.squeeze().to(DEV)
        self.masks = tuple(getattr(data, f'{s}_mask').to(DEV) for s in ('train', 'val', 'test'))
        self.n = self.y.shape[0]


def score(T, logits):
    p = logits.argmax(1)
    return dict(val=acc(p, T.y, T.masks[1]), test=acc(p, T.y, T.masks[2]), f1=macro_f1(p, T.y, T.masks[2], T.C))


def learnable_head(T, L, efficient=True):
    """DIVERGE learnable head on a list of logits, selected on validation.  The SPLIT seed is passed (a wrong seed silently picks another split)."""
    aug = getattr(T, 'n_base', None) is not None and T.n != T.n_base            # augmented nodes: only the original tuner knows modified datasets
    if efficient and not aug:
        from made_large_graphs.efficient_ensemble import tune_ensemble_hyperparameter_efficient as tune
    else:
        from ensemble.ensemble_gnns_learning import tune_ensemble_hyperparameter as tune
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        extra = dict(modified_datasets_list=[T.aug_dataset]) if aug else {}
        res, params, _ = tune(T.dataset, None, None, does_report_training_process=False, **extra, ensemble_approaches='learnable', reporter=None, llm_name=T.llm,
                              peft_type='lora', visualize_best=False, predictions_list=list(L), supervised=(T.protocol == 'supervised'),
                              seed=T.seed if T.protocol == 'supervised' else None, select_split='val')
    return dict(val=res['val']['accuracy'], test=res['test']['accuracy'], f1=res['test']['macro_f1'], params=str(params))


def screen(T, L, margin):
    v = [acc(l.argmax(1), T.y, T.masks[1]) for l in L]
    return [l for l, x in zip(L, v) if x >= max(v) - margin]


def d2_members(names, dataset, llm):
    """MAD-E (S2+S4) pool = the diagonal-encoder member of every init + the relation member of every init, taken from the already exported members."""
    from made.core import DIAG_ENCODERS, INITS, tuned_rel
    m, model = tuned_rel(dataset, llm)
    inits = [i for i in INITS if f'init/SAGE_{i}' in names]
    want = []
    for k, i in enumerate(inits):
        enc = DIAG_ENCODERS[k % len(DIAG_ENCODERS)]
        want.append(f'init/SAGE_{i}' if enc == 'SAGE' else f'encoder/{enc}_{i}')
        want.append(f'view/{model}_{m}_{i}')
    return [names.index(w) for w in want if w in names] if all(w in names for w in want) else []


def run(dataset, llm='llama_3.2_1B', seed=42, rep=0, protocol='supervised', heads=('uniform', 'learnable'), learnable_subsets=('all', 'init'), margin=5.0,
        root=store.ROOT_DEFAULT, efficient=True, csv_path=OUT_CSV, subsets_wanted=None):
    run_dir = store.run_dir(dataset, llm, protocol, seed, rep, root)
    names, L, res, ax_of = store.load_axes(run_dir, device=DEV)
    axes_present = [a for a in store.AXES if a in ax_of]
    T = Targets(dataset, llm, seed, protocol, run_dir)
    print('=' * 88)
    print(f'MAD-E staged | stage 2 combine | dataset={dataset} llm={llm} protocol={protocol} seed={seed} rep={rep}\nmembers: ' +
          ', '.join(f'{a}={ax_of.count(a)}' for a in axes_present) + f'  (total {len(names)})')
    print('=' * 88, flush=True)
    idx = lambda axs, keep=True: [i for i, a in enumerate(ax_of) if (a in axs) == keep]
    subsets = {'all': list(range(len(names)))}
    if 'init' in axes_present:
        subsets['init'] = idx(['init'])
    for a in axes_present:
        subsets[f'axis:{a}'] = idx([a])
        if len(axes_present) > 1:
            subsets[f'minus:{a}'] = idx([a], keep=False)
    dd = d2_members(names, dataset, llm)
    if dd:
        subsets['d2'] = dd
    if subsets_wanted:
        subsets = {k: v for k, v in subsets.items() if k in subsets_wanted}
    rows = []

    def add(sub, head, Lsub, sc, extra=''):
        rows.append(dict(dataset=dataset, llm=llm, protocol=protocol, seed=seed, rep=rep, subset=sub, head=head, n_members=len(Lsub), val=sc['val'], test=sc['test'],
                         f1=sc['f1'], head_params=extra, created=datetime.now().strftime('%Y-%m-%d %H:%M')))
        print(f'  {sub:18s} {head:18s} n={len(Lsub):3d}  val {sc["val"]:6.2f}  test {sc["test"]:6.2f}', flush=True)

    for sub, ix in subsets.items():
        Ls = [L[i] for i in ix]
        if not Ls:
            continue
        if 'uniform' in heads:
            add(sub, 'uniform', Ls, score(T, torch.stack(Ls).mean(0)))
            kept = screen(T, Ls, margin)
            add(sub, 'uniform_screened', kept, score(T, torch.stack(kept).mean(0)))
        if 'learnable' in heads and (sub in learnable_subsets or 'all_subsets' in learnable_subsets):
            t0 = time.time()
            e = learnable_head(T, Ls, efficient)
            add(sub, 'learnable', Ls, e, e['params'])
            kept = screen(T, Ls, margin)
            e = learnable_head(T, kept, efficient)
            add(sub, 'learnable_screened', kept, e, e['params'])
    sc_or = (torch.stack([l.argmax(1) == T.y for l in L]).any(0))[T.masks[2]].float().mean().item() * 100
    print(f'  oracle (any member right, test): {sc_or:.2f}')
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    old = pd.read_csv(csv_path) if os.path.exists(csv_path) else pd.DataFrame()
    key = ['dataset', 'llm', 'protocol', 'seed', 'rep', 'subset', 'head']
    if len(old):
        old = old.merge(df[key].drop_duplicates().assign(_drop=1), on=key, how='left')
        old = old[old['_drop'].isna()].drop(columns='_drop')
    pd.concat([old, df], ignore_index=True).to_csv(csv_path, index=False)
    print(f'[OK] {len(df)} rows -> {csv_path}')
    return df


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='MAD-E staged, stage 2: combine the saved logits (uniform / learnable, optionally screened)')
    ap.add_argument('--dataset_name', default='cora')
    ap.add_argument('--llm_name', default='llama_3.2_1B')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--protocol', default='supervised', choices=['supervised', 'semi'])
    ap.add_argument('--protocol_name', default=None, help="run-directory protocol field, e.g. semi-augFull-selected (semi only)")
    ap.add_argument('--subsets', default=None, help='comma list of subsets to evaluate (default: all of them)')
    ap.add_argument('--heads', default='uniform,learnable')
    ap.add_argument('--learnable_subsets', default='all,init', help="comma list of subsets for the learnable head ('all_subsets' = every subset)")
    ap.add_argument('--margin', type=float, default=5.0, help='screening margin (validation points below the best member)')
    ap.add_argument('--root', default=store.ROOT_DEFAULT)
    ap.add_argument('--original_head', action='store_true', help='use ensemble.tune_ensemble_hyperparameter instead of the memory-bounded one')
    a = ap.parse_args()
    run(a.dataset_name, a.llm_name, a.seed, a.rep, a.protocol_name or a.protocol, tuple(x.strip() for x in a.heads.split(',')), tuple(x.strip() for x in a.learnable_subsets.split(',')),
        a.margin, a.root, not a.original_head, subsets_wanted=[x.strip() for x in a.subsets.split(',')] if a.subsets else None)
