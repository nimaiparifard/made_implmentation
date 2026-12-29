"""Detect LoRA adapters whose fine-tuning COLLAPSED (never left the chance-level plateau), from their cached LLM logits - CPU only, no GPU, no LLM.

Criterion (never looks at test nodes): accuracy of the LLM logits on the TRAIN + VALIDATION nodes of the run's split.  A healthy fine-tuned LLM fits its
training nodes (>= ~0.8); a collapsed one stays near chance (CiteSeer, 6 classes: ~0.2).  Default threshold 0.5.

  scan   python -m made_research.tools.find_collapsed --datasets citeseer --llm llama_3.2_1B --init orthogonal --seeds 42 43 44 45 --out list.txt
         prints a table and writes one line "dataset llm init seed" per collapsed adapter
  check  python -m made_research.tools.find_collapsed --file <cache.pt> --dataset citeseer --split_seed 42       exit code 0 = healthy, 1 = collapsed
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
_load = torch.load


def _load_cpu(*a, **k):
    k.setdefault('map_location', 'cpu')
    return _load(*a, **k)


torch.load = _load_cpu


def cache_path(llm, ds, init, seed):
    return os.path.join(ROOT, 'artifacts', 'cache', f'{llm}_{ds}_seqcls_lora_init-{init}_pool-mean_seed{seed}_semi_supervised.pt')


def fit_accuracy(file, dataset, split_seed):
    """accuracy of the cached LLM logits on the train+val nodes of the 60/20/20 split with seed `split_seed`"""
    from common import load_graph_dataset_for_tape
    data, C, _ = load_graph_dataset_for_tape(dataset, 'cpu', re_split=1, path_prefix=ROOT, seed=split_seed)
    d = torch.load(file, weights_only=False)
    y = data.y.squeeze().cpu()
    m = (data.train_mask | data.val_mask).cpu()
    pred = d['logits'].float().argmax(1)
    bad = bool(torch.isnan(d['embeddings'].float()).any() or torch.isnan(d['logits'].float()).any())
    return float((pred[m] == y[m]).float().mean()), float(d['embeddings'].float().std()), bad


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--datasets', nargs='+', default=['citeseer'])
    ap.add_argument('--llm', default='llama_3.2_1B')
    ap.add_argument('--init', default='orthogonal')
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    ap.add_argument('--threshold', type=float, default=0.5)
    ap.add_argument('--out', default=None)
    ap.add_argument('--file', default=None)
    ap.add_argument('--dataset', default=None)
    ap.add_argument('--split_seed', type=int, default=None)
    a = ap.parse_args()
    if a.file:
        acc, std, nan = fit_accuracy(a.file, a.dataset, a.split_seed)
        ok = acc >= a.threshold and not nan
        print(f'[check] {os.path.basename(a.file)}: train+val accuracy {acc:.3f}, embedding std {std:.3f}, nan={nan} -> {"HEALTHY" if ok else "COLLAPSED"}')
        sys.exit(0 if ok else 1)
    lines = []
    print(f'{"dataset":10s} {"llm":14s} {"init":11s} {"seed":>5s} {"train+val acc":>14s} {"emb std":>8s}  status')
    for ds in a.datasets:
        for s in a.seeds:
            f = cache_path(a.llm, ds, a.init, s)
            if not os.path.exists(f):
                print(f'{ds:10s} {a.llm:14s} {a.init:11s} {s:>5d}   (no cache)')
                continue
            acc, std, nan = fit_accuracy(f, ds, s)
            bad = acc < a.threshold or nan
            print(f'{ds:10s} {a.llm:14s} {a.init:11s} {s:>5d} {acc:>14.3f} {std:>8.3f}  {"COLLAPSED" if bad else "ok"}')
            if bad:
                lines.append(f'{ds} {a.llm} {a.init} {s}')
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, 'w').write('\n'.join(lines) + ('\n' if lines else ''))
    print(f'{len(lines)} collapsed adapter(s)' + (f' -> {a.out}' if a.out else ''))
