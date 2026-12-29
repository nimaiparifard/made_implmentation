"""Shared definitions of the multi-LLM study: which LLMs, where their adapters / embedding caches live, and the file-name rules of the two protocols.

protocol 'sup'   supervised 60/20/20, LoRA seed s fine-tuned on split s  (cache ..._seed<s>_semi_supervised.pt; the 'semi_supervised' suffix is historical)
protocol 'semi'  semi-supervised, the datasets' PUBLIC split (Cora 140/500/2068, CiteSeer 120/500/2566); LoRA replica s -> cache ..._seed<s>_split0_semi_supervised.pt
                 (for llama the replica 42 is the original un-seeded cache, as in tags_data_augmentation/semi_study/semi_task.py)
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CACHE = os.path.join(ROOT, 'artifacts', 'cache')
INITS = ['pissa', 'orthogonal', 'gaussian', 'loftq', 'eva']
LLMS = ['llama_3.2_1B', 'gemma2_2B', 'smollm2_1.7B', 'qwen2.5_1.5B', 'tinyllama_1.1B']
HP_LLM = 'llama_3.2_1B'            # GNN hyper-parameters of EVERY pool come from this LLM's tuned files, so that pools differ only by their members' embeddings
SEEDS = {'sup': [42, 43, 44, 45], 'semi': [42, 43, 44]}


def cache_file(llm, ds, init, proto, seed):
    base = f'{llm}_{ds}_seqcls_lora_init-{init}_pool-mean'
    if proto == 'sup':
        return os.path.join(CACHE, f'{base}_seed{seed}_semi_supervised.pt')
    if llm == 'llama_3.2_1B' and seed == 42:
        return os.path.join(CACHE, f'{base}_semi_supervised.pt')
    return os.path.join(CACHE, f'{base}_seed{seed}_split0_semi_supervised.pt')


def adapter_dir(llm, ds, init, proto, seed):
    tag = f'_seed{seed}' if proto == 'sup' else f'_seed{seed}_split0'
    return os.path.join(ROOT, 'artifacts', f'{llm}_{ds}_seqcls_lora_semi_supervised_init_type_{init}{tag}')


def has_adapter(llm, ds, init, proto, seed):
    d = adapter_dir(llm, ds, init, proto, seed)
    return os.path.exists(os.path.join(d, 'adapter_model.safetensors'))
