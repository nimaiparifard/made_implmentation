"""Prompt axis: re-embed every node text WITH a prompt template through the SAME fine-tuned LoRA adapter.

The adapters were fine-tuned on raw text (no prompt), so a prompted input is a deliberate distribution shift: the embedding stays
class-informative but is read "differently".  Saved to artifacts/cache/<llm>_<ds>_seqcls_lora_init-<init>_pool-mean_seed<s>_prompt<P>.pt
(existing caches are never touched).   python -m made_research.make_prompt_embeddings --prompts A B
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cache.cache_embedding_with_diffrent_init_weights import CacheEmbeddingDiffrentInitWeights  # noqa: E402
from config import setup_finetuning_cfg  # noqa: E402
from dataset.dataset_loader import TagsDataset  # noqa: E402
from adapter_dir import get_semi_supervised_adapter_dir, lora_run_tag  # noqa: E402

PROMPTS = {
    'A': ('Below is the text of a scientific paper. Task: identify its research topic.\n\n', '\n\nThe research topic of this paper is:'),
    'B': ('Paper content: ', '\nName the field of study and its key technical concepts in one phrase:'),
}
INITS = ['pissa', 'orthogonal', 'gaussian', 'loftq', 'eva']


def out_path(llm, ds, init, seed, P):
    return os.path.join(ROOT, 'artifacts', 'cache', f'{llm}_{ds}_seqcls_lora_init-{init}_pool-mean_seed{seed}_prompt{P}.pt')


def run(ds, llm, seed, init, P):
    path = out_path(llm, ds, init, seed, P)
    if os.path.exists(path):
        return
    t0 = time.time()
    cfg = setup_finetuning_cfg(dataset_name=ds, llm_name=llm, peft_type='lora')
    cfg.peft.init_lora_weights = init
    cfg.dataset.seed = seed
    adapter_dir = f'{get_semi_supervised_adapter_dir(cfg)}{lora_run_tag(seed, None, None)}'
    c = CacheEmbeddingDiffrentInitWeights(cfg, adapter_dir=adapter_dir, pooling='mean')
    pre, post = PROMPTS[P]
    tok = c.tokenizer
    budget = c.max_length - len(tok(pre + post, add_special_tokens=False)['input_ids']) - 8
    cut = tok(list(c.dataset.raw_texts), truncation=True, max_length=budget, add_special_tokens=False)['input_ids']
    texts = [pre + tok.decode(ids) + post for ids in cut]
    c.encodings = tok(texts, truncation=True, max_length=c.max_length, padding=True, return_tensors=None)
    c.tag_dataset = TagsDataset(c.encodings, c.labels)
    c.build_cache()
    torch.save(c.cache_dict, path)
    print(f'[ok] {ds} {llm} seed{seed} {init} prompt{P}  {time.time() - t0:.0f}s', flush=True)
    del c
    torch.cuda.empty_cache()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompts', nargs='+', default=['A', 'B'])
    ap.add_argument('--datasets', nargs='+', default=['cora', 'citeseer'])
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45])
    ap.add_argument('--llm', default='llama_3.2_1B')
    ap.add_argument('--inits', nargs='+', default=INITS)
    a = ap.parse_args()
    for P in a.prompts:
        for ds in a.datasets:
            for s in a.seeds:
                for i in a.inits:
                    run(ds, a.llm, s, i, P)
