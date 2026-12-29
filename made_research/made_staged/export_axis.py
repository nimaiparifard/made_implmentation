"""
STAGE 1 of the staged MAD-E pipeline: train the members of one or more diversity AXES (pools), ONE MEMBER AT A TIME, and save for every member
  <member>_logits.pt   best-epoch full-graph logits (+ val/test, time, VRAM)
  <member>_gnn.pt      best-epoch GNN weights + recipe to rebuild it
under artifacts/made_logits/<dataset>/<llm>_<protocol>_seed<seed>_rep<rep>/<axis>/  (see store.py).
Members whose files are up to date (same code version / hyper-parameters / embedding caches) are skipped, so the run can be stopped and resumed.
GPU memory is released after every member; run ONE PROCESS PER AXIS (the .bat does) to also avoid the LLM-less but still real allocator growth.

    python -m made_research.made_staged.export_axis --dataset_name cora --seed 42 --axes init,encoder
    python -m made_research.made_staged.export_axis --dataset_name cora --seed 42 --axes objective     (needs the init axis first: distillation teacher)
STAGE 2 (combine the saved logits, uniform / learnable / screened) is combine.py.
"""
import argparse
import gc
import glob
import os
import shutil
import time
from datetime import datetime

import torch

from made import core as _core
from made.core import DEV, ENCODERS, REL_MODELS, Task

_core.SPARSE_AGG = True            # SAGE / GIN members: sparse aggregation, no [E, F] message tensor (core.agg_graph)
from made_research.made_staged import members, store


def make_task(dataset, llm, seed, rep, protocol, semi=None):
    """semi = dict(slug, tag, small, lora_seed): a configuration of semi_cfg.py (arm / edge rule / pseudo-label handling / hp file of the study)."""
    if protocol == 'semi':
        from made_research.made_staged import semi_cfg
        from tags_data_augmentation.semi_study.semi_task import SemiTask, aug_cache_path, base_cache_path
        semi = semi or dict(slug='base', tag='', small=True, lora_seed=None)
        c = semi_cfg.configs(dataset, semi['tag'], semi['small'])[semi['slug']]
        ls = semi['lora_seed']
        t = SemiTask(dataset, llm=llm, repeat=rep, lora_seed=ls, **c['kw'])
        t.semi_cfg = dict(slug=semi['slug'], tag=semi['tag'], lora_seed=ls, kw={k: v for k, v in c['kw'].items() if k != 'hp_file'}, label=c['label'])
        files = [base_cache_path(dataset, llm, i, ls) for i in t.inits]
        if c['kw']['arm'] != 'base':
            var = c['kw'].get('variant')
            av = f'{var}_seed{ls}' if (ls is not None and var) else var
            files += [aug_cache_path(dataset, llm, i, av) for i in t.inits]
        t.emb_files = [(os.path.basename(f), os.path.getmtime(f) if os.path.exists(f) else None) for f in files]
        return t
    from made_research.run_more_datasets import RepTask
    return Task(dataset, llm, seed) if (dataset in ('cora', 'citeseer') and rep == 0) else RepTask(dataset, llm, seed, rep)


def embedding_files(task, protocol, seed):
    if getattr(task, 'emb_files', None) is not None:
        return task.emb_files
    out = []
    for i in task.inits:
        try:
            if protocol == 'semi':
                from tags_data_augmentation.semi_study.semi_task import base_cache_path
                p = base_cache_path(task.dataset, task.llm, i, None)
            else:
                from config import setup_finetuning_cfg
                from dataset.data_utils import resolve_init_cache_path
                p = resolve_init_cache_path(setup_finetuning_cfg(task.dataset, task.llm, 'lora'), i, seed=seed)
            out.append((i, os.path.basename(p), os.path.getmtime(p) if os.path.exists(p) else None))
        except Exception:
            out.append((i, None, None))
    return out


def enc_of(name):
    t = name.split('_')[0]
    return t if t in ENCODERS or t in REL_MODELS else 'SAGE'


def hp_for(task, name):
    return {k: v for k, v in task.hp(enc_of(name)).items() if k != 'source'}


def free_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def export(dataset, llm='llama_3.2_1B', seed=42, rep=0, protocol='supervised', axes=None, overwrite=False, save_weights=True, root=store.ROOT_DEFAULT, semi=None):
    axes = axes or store.AXES
    task = make_task(dataset, llm, seed, rep, protocol, semi)
    split_seed = getattr(task, 'split_seed', seed)
    pname = protocol
    if protocol == 'semi':
        from made_research.made_staged import semi_cfg
        pname = semi_cfg.proto_name(semi['slug'], semi['lora_seed'])
        seed = semi['lora_seed'] if semi['lora_seed'] is not None else 0
    run = store.run_dir(dataset, llm, pname, seed, rep, root)
    work = os.path.join(run, '_work')
    os.makedirs(work, exist_ok=True)
    for f in glob.glob(os.path.join(task.dir, 'scores__*.pt')):          # re-use the (expensive, label-free) link-predictor scores
        if not os.path.exists(os.path.join(work, os.path.basename(f))):
            shutil.copy(f, work)
    task.dir = work
    emb = embedding_files(task, protocol, split_seed)
    if protocol == 'semi':                                              # labels / masks of this task, for the combine stage (no embeddings needed there)
        os.makedirs(run, exist_ok=True)
        torch.save(dict(y=task.y.cpu(), masks=[m.cpu() for m in task.masks], C=int(task.C), n=int(task.n), n_base=int(task.n_base), n_aug_kept=int(task.n_aug_kept),
                        semi_cfg=task.semi_cfg), os.path.join(run, 'task_meta.pt'))
    print('=' * 88)
    print(f'MAD-E staged | stage 1 export | dataset={dataset} llm={llm} protocol={protocol} seed={seed} rep={rep} axes={axes}\nOutput: {run}')
    print('=' * 88, flush=True)
    done = skipped = 0
    for axis in axes:
        for name, fn, group in members.jobs(task, axis, run_dir=run):
            names = group or [name]
            fps = {n: dict(code=store.CODE_VERSION, dataset=dataset, llm=llm, protocol=pname, seed=int(seed), rep=int(rep), axis=axis, member=n,
                           hp=hp_for(task, n), hp_source=task.hp(enc_of(n)).get('source'), embeddings=emb, n_nodes=int(task.n), **({'semi': task.semi_cfg} if hasattr(task, 'semi_cfg') else {})) for n in names}
            up = all(store.is_current(store.logits_path(run, axis, n), fps[n]) and (not save_weights or os.path.exists(store.weights_path(run, axis, n))) for n in names)
            if up and not overwrite:
                skipped += len(names)
                print(f'[{axis}/{name}] up to date, skipped', flush=True)
                continue
            t0 = time.time()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            out = fn()
            outs = out if group else {name: out}
            cost = dict(time_sec=round(time.time() - t0, 2), peak_vram_mb=(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None)
            for n, r in outs.items():
                meta = dict(created=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), dataset=dataset, llm=llm, protocol=pname, seed=int(seed), rep=int(rep),
                            axis=axis, member=n, fingerprint=fps[n], stage_cost=cost)
                store.save_member(run, axis, n, r['logits'], r, meta, state_dict=r.get('state_dict') if save_weights else None, recipe=r.get('recipe'),
                                  hp=hp_for(task, n), input_dim=r.get('input_dim'), num_classes=int(task.C))
                done += 1
                print(f'[{axis}/{n}] val {r["val"]:.2f} test {r["test"]:.2f} epochs {r["epochs"]} ({cost["time_sec"]:.0f}s) -> saved', flush=True)
            del out, outs
            free_memory()
    print(f'[OK] exported {done} member(s), skipped {skipped} up-to-date -> {run}')
    return run


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='MAD-E staged, stage 1: train the members of the chosen axes one by one and save logits + GNN weights')
    ap.add_argument('--dataset_name', default='cora')
    ap.add_argument('--llm_name', default='llama_3.2_1B')
    ap.add_argument('--seed', type=int, default=42, help='LoRA / split seed (supervised) ')
    ap.add_argument('--rep', type=int, default=0, help='GNN repeat (changes only the GNN training seeds)')
    ap.add_argument('--protocol', default='supervised', choices=['supervised', 'semi'])
    ap.add_argument('--semi_slug', default='base', help="semi only: base | augLLM | augFull-plain | augFull-selected (see semi_cfg.py)")
    ap.add_argument('--semi_tag', default='', help="semi only: '' (Cora/CiteSeer study) or _pubwiki")
    ap.add_argument('--semi_small', type=int, default=0)
    ap.add_argument('--lora_seed', default='none', help="semi only: LoRA replica (none = the original run)")
    ap.add_argument('--axes', default=','.join(store.AXES), help=f'comma-separated subset of {store.AXES}')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--no_weights', action='store_true', help='save only the logits')
    ap.add_argument('--root', default=store.ROOT_DEFAULT)
    a = ap.parse_args()
    export(a.dataset_name, a.llm_name, a.seed, a.rep, a.protocol, [x.strip() for x in a.axes.split(',') if x.strip()], a.overwrite, not a.no_weights, a.root,
           semi=dict(slug=a.semi_slug, tag=a.semi_tag, small=bool(a.semi_small), lora_seed=(None if a.lora_seed == 'none' else int(a.lora_seed))) if a.protocol == 'semi' else None)
