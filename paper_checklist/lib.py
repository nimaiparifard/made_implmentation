"""Helpers of the paper checklist: paths, CSV access, completeness checks that never touch the GPU."""
import importlib.util
import os
import shutil
import subprocess
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'made_research', 'results')
SEMI = os.path.join(ROOT, 'tags_data_augmentation', 'semi_study', 'results')
STATE = os.path.join(ROOT, 'results', 'run_status', 'checklist')
BACKUP = os.path.join(ROOT, 'results', '_checklist_backup')
os.makedirs(STATE, exist_ok=True)

DATASETS4 = ['cora', 'citeseer', 'pubmed', 'wikics']
SMALL2 = ['cora', 'citeseer']
SEEDS4 = [42, 43, 44, 45]
INITS = ['pissa', 'orthogonal', 'gaussian', 'loftq', 'eva']
LLMS = ['llama_3.2_1B', 'gemma2_2B', 'smollm2_1.7B', 'qwen2.5_1.5B', 'tinyllama_1.1B']


def read_csv(path):
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def mtime(path):
    return os.path.getmtime(path) if os.path.exists(path) else 0.0


def newest(paths):
    return max([mtime(p) for p in paths] + [0.0])


def backup(path):
    """Copy a result file to results/_checklist_backup before it is changed."""
    if not os.path.exists(path):
        return
    os.makedirs(BACKUP, exist_ok=True)
    shutil.copy2(path, os.path.join(BACKUP, time.strftime('%Y%m%d_%H%M%S_') + os.path.basename(path)))


def drop_rows(path, mask_fn):
    """Remove the rows selected by mask_fn(df) from a CSV (a backup is kept). Returns the number of removed rows."""
    d = read_csv(path)
    if d.empty:
        return 0
    m = mask_fn(d)
    n = int(m.sum())
    if n:
        backup(path)
        d[~m].to_csv(path, index=False)
    return n


def has_module(name):
    return importlib.util.find_spec(name) is not None


def weights_present(llm):
    d = os.path.join(ROOT, 'local_models', llm)
    if not os.path.isdir(d):
        return False
    fs = os.listdir(d)
    return (any(f.endswith(('.safetensors', '.bin')) for f in fs) and 'config.json' in fs
            and any(f.startswith('tokenizer') for f in fs))


def py_out(args, env_extra=None, timeout=600):
    """Run `python <args>` (CPU only) and return its stdout; used by checks that need the repo's own scanners."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1', PYTHONIOENCODING='utf-8')
    env.update(env_extra or {})
    r = subprocess.run([sys.executable] + args, cwd=ROOT, env=env, capture_output=True, text=True,
                       encoding='utf-8', errors='replace', timeout=timeout)
    return (r.stdout or '') + (r.stderr or '')


def bar(done, total, w=20):
    f = 0 if total == 0 else int(round(w * min(done, total) / total))
    return '[' + '#' * f + '.' * (w - f) + ']'
