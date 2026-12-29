"""TRUE low-label regime: fine-tune the LoRA adapter with only pct% of the nodes as labelled training data (and the same number as validation),
then cache the embeddings of ALL nodes.  One process per (dataset, pct, seed, init) (a new LLM per process avoids the VRAM leak).

  python -m made_research.lowlabel_true.train_lowlabel --dataset_name cora --pct 2 --seed 42 --init pissa

split = the seed's 60/20/20 split (same as the supervised study); train/val are random subsets of its train/val nodes, test = its full test set.
Epochs are scaled so that the number of optimizer steps stays ~ that of the 140-node semi-supervised setting (~420 sample passes / k).
Outputs: artifacts/lowlabel/<llm>_<ds>_p<pct>_s<seed>_<init>/ (adapter) and artifacts/cache/<llm>_<ds>_lowlabel_p<pct>_s<seed>_init-<init>_pool-mean.pt
"""
import argparse
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from cache.cache_embedding_with_diffrent_init_weights import CacheEmbeddingDiffrentInitWeights  # noqa: E402
from common import load_graph_dataset_for_tape  # noqa: E402
from config import setup_finetuning_cfg  # noqa: E402
from report.reporter import ReportResults  # noqa: E402
from train_llm.train import Train  # noqa: E402


def lowlabel_masks(data, seed, pct):
    n = data.num_nodes
    k = max(int(round(pct / 100 * n)), 2 * int(data.y.max() + 1))
    rng = np.random.default_rng(1000 + seed)
    tr_all, va_all = [m.nonzero().squeeze(1).cpu().numpy() for m in (data.train_mask, data.val_mask)]
    tr = rng.choice(tr_all, size=min(k, len(tr_all)), replace=False)
    va = rng.choice(va_all, size=min(k, len(va_all)), replace=False)
    mk = lambda idx: torch.zeros(n, dtype=torch.bool).index_fill_(0, torch.as_tensor(idx), True)
    return mk(tr), mk(va), data.test_mask.cpu().clone(), k


def adapter_path(llm, ds, pct, seed, init):
    return os.path.join(ROOT, 'artifacts', 'lowlabel', f'{llm}_{ds}_p{pct}_s{seed}_{init}')


def cache_path(llm, ds, pct, seed, init):
    return os.path.join(ROOT, 'artifacts', 'cache', f'{llm}_{ds}_lowlabel_p{pct}_s{seed}_init-{init}_pool-mean.pt')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_name', default='cora')
    ap.add_argument('--llm_name', default='llama_3.2_1B')
    ap.add_argument('--pct', type=float, default=2)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--init', default='pissa')
    a = ap.parse_args()
    pct = int(a.pct) if float(a.pct).is_integer() else a.pct
    out = cache_path(a.llm_name, a.dataset_name, pct, a.seed, a.init)
    if os.path.exists(out):
        print('exists', out); sys.exit(0)
    cfg = setup_finetuning_cfg(dataset_name=a.dataset_name, llm_name=a.llm_name, peft_type='lora')
    cfg.peft.init_lora_weights = a.init
    cfg.dataset.seed = a.seed
    data, C, texts = load_graph_dataset_for_tape(a.dataset_name, 'cpu', re_split=1, path_prefix=ROOT, seed=a.seed)
    tr, va, te, k = lowlabel_masks(data, a.seed, pct)
    ds = data.clone()
    ds.y = data.y.squeeze()
    ds.train_mask, ds.val_mask, ds.test_mask = tr, va, te
    ds.raw_texts = list(texts)
    epochs = int(max(3, round(420 / k)))
    cfg.training_args.num_train_epochs = epochs
    cfg.training_args.seed = a.seed
    run = os.path.basename(adapter_path(a.llm_name, a.dataset_name, pct, a.seed, a.init))
    cfg.training_args.output_dir = os.path.join('outputs', run)
    cfg.training_args.logging_dir = os.path.join('logs', run)
    print(f'[lowlabel] {a.dataset_name} pct={pct} k={k} epochs={epochs} seed={a.seed} init={a.init}', flush=True)
    reporter = ReportResults(cfg, save_dir=os.path.join('results', 'train_info', 'lowlabel', run), init_approach=a.init)
    adir = adapter_path(a.llm_name, a.dataset_name, pct, a.seed, a.init)
    train = Train(cfg, adir, reporter, split=1, split_seed=a.seed, use_augmented_nodes=True, augmented_dataset=ds)
    train.process()
    del train
    torch.cuda.empty_cache()
    c = CacheEmbeddingDiffrentInitWeights(cfg, adapter_dir=adir, pooling='mean')
    c.build_cache()
    torch.save(c.cache_dict, out)
    print('[ok]', out, flush=True)
