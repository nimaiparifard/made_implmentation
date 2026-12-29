"""Recover a healthy LoRA adapter from the BEST-VALIDATION checkpoint of the retried (collapsed) runs.

The retried runs of CiteSeer / llama / orthogonal diverge after ~1.5 epochs, but the HF Trainer had already saved a checkpoint with good validation accuracy
(save_strategy=best), and load_best_model_at_end did not restore it, so the collapsed final weights were used.  This tool
  1. lists every kept checkpoint of every try (outputs/<llm>_<ds>_seqcls_lora_semi_supervised_init_type_<init>_seed<TS>_split<S>/checkpoint-N) with the
     Trainer's VALIDATION accuracy at that step,
  2. picks the one with the highest VALIDATION accuracy (test nodes are never looked at),
  3. with --apply: copies its adapter files over the adapter dir of that try (the collapsed final weights are kept as adapter_model.final_collapsed.safetensors)
     and removes the embedding cache of that try, so that the caching step re-extracts the embeddings from the recovered adapter.

    python -m made_research.tools.recover_best_checkpoint --dataset citeseer --llm llama_3.2_1B --init orthogonal --split_seed 42 [--apply]
prints one line  TRY_SEED=<TS> STEP=<N> VAL=<acc>  for the chosen candidate (parsed by the .bat).
"""
import argparse
import glob
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def candidates(llm, ds, init, split_seed):
    pat = os.path.join(ROOT, 'outputs', f'{llm}_{ds}_seqcls_lora_semi_supervised_init_type_{init}_seed*_split{split_seed}')
    out = []
    for run in sorted(glob.glob(pat)):
        m = re.search(rf'_seed(\d+)_split{split_seed}$', run)
        if not m:
            continue
        for ck in sorted(glob.glob(os.path.join(run, 'checkpoint-*'))):
            step = int(ck.rsplit('-', 1)[1])
            sf = os.path.join(ck, 'trainer_state.json')
            if not (os.path.exists(sf) and os.path.exists(os.path.join(ck, 'adapter_model.safetensors'))):
                continue
            hist = json.load(open(sf))['log_history']
            ev = [h['eval_accuracy'] for h in hist if 'eval_accuracy' in h and h.get('step') == step]
            if ev:
                out.append(dict(try_seed=int(m.group(1)), step=step, val=float(ev[-1]), ckpt=ck, run=run))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='citeseer')
    ap.add_argument('--llm', default='llama_3.2_1B')
    ap.add_argument('--init', default='orthogonal')
    ap.add_argument('--split_seed', type=int, required=True)
    ap.add_argument('--apply', action='store_true')
    a = ap.parse_args()
    c = candidates(a.llm, a.dataset, a.init, a.split_seed)
    if not c:
        print('NO CHECKPOINTS FOUND')
        raise SystemExit(2)
    for x in sorted(c, key=lambda z: -z['val'])[:8]:
        print(f"  try seed {x['try_seed']:4d}  step {x['step']:4d}  validation accuracy {x['val']:.4f}")
    best = max(c, key=lambda z: z['val'])
    print(f"TRY_SEED={best['try_seed']} STEP={best['step']} VAL={best['val']:.4f}")
    if a.apply:
        adir = os.path.join(ROOT, 'artifacts', f"{a.llm}_{a.dataset}_seqcls_lora_semi_supervised_init_type_{a.init}_seed{best['try_seed']}_split{a.split_seed}")
        cache = os.path.join(ROOT, 'artifacts', 'cache', f"{a.llm}_{a.dataset}_seqcls_lora_init-{a.init}_pool-mean_seed{best['try_seed']}_split{a.split_seed}_semi_supervised.pt")
        final = os.path.join(adir, 'adapter_model.safetensors')
        keep = os.path.join(adir, 'adapter_model.final_collapsed.safetensors')
        if os.path.exists(final) and not os.path.exists(keep):
            shutil.copy2(final, keep)
        for f in ('adapter_model.safetensors', 'adapter_config.json'):
            shutil.copy2(os.path.join(best['ckpt'], f), os.path.join(adir, f))
        if os.path.exists(cache):
            os.replace(cache, cache + '.collapsed_final')
        print(f"applied: {best['ckpt']} -> {adir}")


if __name__ == '__main__':
    main()
