"""The checklist of every experiment the two papers (data-augmentation paper = AUG, MAD-E paper = MADE) still need.

Every task has
    check()  -> (done, total, detail)     reads result files only (no GPU); a task is finished when done == total
    build()  -> [(command, env), ...]     the commands that finish it (existing resumable .bat / python modules)
    pre / finalize                        optional hooks (stale-result invalidation after a fix)
The order of TASKS is the order of execution: internet first, then the cheap results of both papers, then the heavy GPU studies.
"""
import json
import os
import re

import pandas as pd

from paper_checklist import lib as L
from paper_checklist.lib import (DATASETS4, INITS, LLMS, RES, ROOT, SEEDS4, SEMI, SMALL2, STATE, mtime, newest, read_csv)

SUP_SEEDS = SEEDS4
SEMI_SEEDS = [42, 43, 44]
SEMI_REPS = [0, 1, 2]
LLM0 = 'llama_3.2_1B'


def _common():
    from made_research.multi_llm import common as C
    return C


def cache_path(llm, ds, init, proto, seed):
    return _common().cache_file(llm, ds, init, proto, seed)


def llm_complete(llm, ds, proto, seed):
    return all(os.path.exists(cache_path(llm, ds, i, proto, seed)) for i in INITS)


def avail_llms(ds, proto, seed):
    return [l for l in LLMS if llm_complete(l, ds, proto, seed)]


def n_dollar(d, t):
    return d, t


# ------------------------------------------------------------------------------------------------------------- phase 0: internet
def check_weights():
    miss = [l for l in ['qwen2.5_1.5B', 'tinyllama_1.1B', 'gemma2_2B'] if not L.weights_present(l)]
    return 3 - len(miss), 3, ('missing: ' + ', '.join(miss)) if miss else 'all weights are in local_models'


def check_libs():
    mods = ['torch', 'torch_geometric', 'transformers', 'peft', 'sklearn', 'scipy', 'pandas', 'lightgbm', 'huggingface_hub', 'statsmodels']
    miss = [m for m in mods if not L.has_module(m)]
    return len(mods) - len(miss), len(mods), ('missing: ' + ', '.join(miss)) if miss else ''


def check_data_local():
    import glob
    miss = []
    for ds in DATASETS4:
        if not (glob.glob(os.path.join(ROOT, 'datasets', f'*{ds}*')) or glob.glob(os.path.join(ROOT, 'dataset', f'*{ds}*'))
                or glob.glob(os.path.join(ROOT, 'cache', f'*{ds}*'))):
            miss.append(ds)
    aug = [ds for ds in DATASETS4 if not os.path.exists(os.path.join(ROOT, 'tags_data_augmentation', 'augmented_data', f'{ds}.json'))]
    d = 4 - len(miss)
    return d, 4, ('no local data for: ' + ','.join(miss) if miss else '') + (' augmented texts missing: ' + ','.join(aug) if aug else '')


# ------------------------------------------------------------------------------------------------------------- collapsed adapters
PENDING = os.path.join(STATE, 'collapsed_pending.json')


def scan_collapsed():
    out = L.py_out(['-W', 'ignore', '-m', 'made_research.tools.find_collapsed', '--datasets', *SMALL2, '--llm', LLM0,
                    '--init', 'orthogonal', '--seeds', *map(str, SUP_SEEDS)])
    units = []
    for line in out.splitlines():
        if 'COLLAPSED' in line:
            t = line.split()
            try:
                units.append((t[0], int(t[3])))
            except Exception:
                pass
    return units


def check_collapsed():
    n = len(scan_collapsed())
    tot = len(SMALL2) * len(SUP_SEEDS)
    return tot - n, tot, f'{n} collapsed orthogonal adapter(s) (train+val accuracy at chance)' if n else 'no collapsed adapter'


def pre_collapsed():
    cur = scan_collapsed()
    old = json.load(open(PENDING)) if os.path.exists(PENDING) else []
    json.dump(sorted(set(map(tuple, old)) | set(cur)), open(PENDING, 'w'))


def invalidate(units):
    """Rows computed with a collapsed adapter are removed (backup in results/_checklist_backup) so that the tasks below recompute them."""
    n = 0
    for ds, s in units:
        sel = lambda d: (d['dataset'] == ds) & (d['seed'] == s)
        for f in ['ensemble_study', 'struct_views', 'diversity_regression_subsets', 'made_staged_results', 'made_staged_lean',
                  'llm_axis', 'prompt_axis_llama_3.2_1B']:
            n += L.drop_rows(os.path.join(RES, f + '.csv'), sel)
        n += L.drop_rows(os.path.join(RES, 'multi_llm.csv'), lambda d: sel(d) & (d['proto'] == 'sup'))
    print(f'[invalidate] removed {n} stale result row(s) for {units}')


def finalize_collapsed():
    if os.path.exists(PENDING):
        units = [tuple(u) for u in json.load(open(PENDING))]
        invalidate(units)
        os.remove(PENDING)


def build_collapsed():
    return [('call scripts\\fix_collapsed_orthogonal.bat', {'DATASETS': ' '.join(SMALL2), 'INIT': 'orthogonal', 'LLM': LLM0})]


# ------------------------------------------------------------------------------------------------------------- supervised LoRA caches
def lora_count(llms, dss, proto, seeds):
    have = tot = 0
    for l in llms:
        for d in dss:
            for s in seeds:
                for i in INITS:
                    tot += 1
                    have += os.path.exists(cache_path(l, d, i, proto, s))
    return have, tot


def check_lora_big():
    h, t = lora_count([LLM0], ['pubmed', 'wikics'], 'sup', SUP_SEEDS)
    return h, t, 'LoRA fine-tuning + embedding caches of PubMed/WikiCS seeds 42-45 (5 inits each)'


def build_lora_big():
    return [('call run_multi_llm_train.bat', {'PROTOS': 'sup', 'LLMS_SUP': LLM0, 'DATASETS': 'pubmed wikics', 'DOWNLOAD': '0',
                                              'NOPAUSE': '1', 'SEEDS_SUP': ' '.join(map(str, SUP_SEEDS))})]


def check_multi_train(proto):
    seeds = SUP_SEEDS if proto == 'sup' else SEMI_SEEDS
    h, t = lora_count(LLMS, SMALL2, proto, seeds)
    miss = [l for l in LLMS if not L.weights_present(l)]
    return h, t, ('weights missing: ' + ','.join(miss)) if miss else ''


def build_multi_train(proto):
    seeds = SUP_SEEDS if proto == 'sup' else SEMI_SEEDS
    e = {'PROTOS': proto, 'DOWNLOAD': '0', 'NOPAUSE': '1', 'DATASETS': ' '.join(SMALL2)}
    if proto == 'sup':
        e.update(LLMS_SUP=' '.join(l for l in LLMS if l != LLM0), SEEDS_SUP=' '.join(map(str, seeds)))
    else:
        e.update(LLMS_SEMI=' '.join(l for l in LLMS if l != LLM0), SEEDS_SEMI=' '.join(map(str, seeds)))
    return [('call run_multi_llm_train.bat', e)]


# ------------------------------------------------------------------------------------------------------------- MAD-E staged
def made_units(dss):
    return [(d, s) for d in dss for s in SUP_SEEDS]


def made_unit_ok(ds, s, df):
    if not llm_complete(LLM0, ds, 'sup', s):
        return False
    x = df[(df.dataset == ds) & (df.seed == s) & (df.rep == 0) & (df.protocol == 'supervised') & (df.subset == 'all')
           & (df['head'] == 'learnable_screened')] if len(df) else df
    if x.empty:
        return False
    t = pd.to_datetime(x['created']).max().timestamp()
    return t >= newest([cache_path(LLM0, ds, i, 'sup', s) for i in INITS])


def check_made(dss):
    df = read_csv(os.path.join(RES, 'made_staged_results.csv'))
    u = made_units(dss)
    ok = [x for x in u if made_unit_ok(*x, df)]
    bad = [f'{d}:{s}' for d, s in u if (d, s) not in ok]
    return len(ok), len(u), ('open: ' + ' '.join(bad)) if bad else ''


def build_made(dss):
    df = read_csv(os.path.join(RES, 'made_staged_results.csv'))
    todo = [f'{d}:{s}' for d, s in made_units(dss) if llm_complete(LLM0, d, 'sup', s) and not made_unit_ok(d, s, df)]
    if not todo:
        return []
    return [('call made_research\\made_staged\\run_made_staged.bat', {'COMBOS': ' '.join(todo), 'REPS': '0', 'NOPAUSE': '1'})]


# ------------------------------------------------------------------------------------------------------------- ensemble study / diversity regression / struct views
def check_ens(dss):
    d = read_csv(os.path.join(RES, 'ensemble_study.csv'))
    u = made_units(dss)
    ok = [(a, s) for a, s in u if len(d) and ((d.dataset == a) & (d.seed == s)).sum() >= 28]
    return len(ok), len(u), ''


def build_ens(dss):
    d = read_csv(os.path.join(RES, 'ensemble_study.csv'))
    todo = [(a, s) for a, s in made_units(dss) if not (len(d) and ((d.dataset == a) & (d.seed == s)).sum() >= 28)]
    if not todo:
        return []
    return [('call run_ensemble_study.bat', {'DATASETS': ' '.join(sorted({a for a, _ in todo})), 'SEEDS': ' '.join(map(str, sorted({s for _, s in todo})))})]


def check_divreg():
    d = read_csv(os.path.join(RES, 'diversity_regression_subsets.csv'))
    u = made_units(SMALL2)
    ok = [(a, s) for a, s in u if len(d) and ((d.dataset == a) & (d.seed == s)).sum() >= 2000]
    fresh = mtime(os.path.join(RES, 'diversity_regression.csv')) >= mtime(os.path.join(RES, 'diversity_regression_subsets.csv'))
    return len(ok) + (1 if fresh else 0), len(u) + 1, '' if fresh else 'regression tables older than the sampled sub-ensembles'


def build_divreg():
    return [('call run_diversity_regression.bat', {'DATASETS': ' '.join(SMALL2), 'SEEDS': ' '.join(map(str, SUP_SEEDS)), 'NSUB': '2000'})]


def check_struct():
    d = read_csv(os.path.join(RES, 'struct_views.csv'))
    u = made_units(SMALL2)
    ok = [(a, s) for a, s in u if len(d) and ((d.dataset == a) & (d.seed == s)).sum() >= 45]
    return len(ok), len(u), ''


def build_struct():
    return [('call run_struct_views.bat', {'NOPAUSE': '1', 'DATASETS': ' '.join(SMALL2), 'SEEDS': ' '.join(map(str, SUP_SEEDS))})]


# ------------------------------------------------------------------------------------------------------------- multi-LLM evaluation
def multi_units():
    for ds in SMALL2:
        for s in SUP_SEEDS:
            yield 'sup', ds, s, 0
        for s in SEMI_SEEDS:
            for r in SEMI_REPS:
                yield 'semi', ds, s, r


def multi_unit_ok(df, proto, ds, s, r):
    av = avail_llms(ds, proto, s)
    if not av or df.empty:
        return False
    x = df[(df.proto == proto) & (df.dataset == ds) & (df.seed == s) & (df.rep == r) & (df.pool == 'mixed')]
    return (not x.empty) and int(x['n'].max()) == 5 * len(av)


def check_multi_eval():
    df = read_csv(os.path.join(RES, 'multi_llm.csv'))
    u = list(multi_units())
    ok = [x for x in u if multi_unit_ok(df, *x)]
    return len(ok), len(u), 'a unit is finished only when its "mixed" pool uses every LLM that is cached for it'


def pre_multi_eval():
    """Rows built before the last LLMs were cached are partial: remove them (backup kept) so the evaluation recomputes the unit."""
    p = os.path.join(RES, 'multi_llm.csv')
    df = read_csv(p)
    if df.empty:
        return
    bad = [(a, b, c, d) for a, b, c, d in multi_units() if ((df.proto == a) & (df.dataset == b) & (df.seed == c) & (df.rep == d)).any()
           and not multi_unit_ok(df, a, b, c, d)]
    if bad:
        L.backup(p)
        keep = pd.Series(True, index=df.index)
        for a, b, c, d in bad:
            keep &= ~((df.proto == a) & (df.dataset == b) & (df.seed == c) & (df.rep == d))
        df[keep].to_csv(p, index=False)
        print(f'[pre] removed the partial rows of {len(bad)} multi-LLM unit(s)')


def build_multi_eval():
    return [('call run_multi_llm_eval.bat', {'NOPAUSE': '1', 'DATASETS': ' '.join(SMALL2), 'SEEDS_SUP': ' '.join(map(str, SUP_SEEDS)),
                                              'SEEDS_SEMI': ' '.join(map(str, SEMI_SEEDS)), 'REPS_SEMI': ' '.join(map(str, SEMI_REPS))})]


# ------------------------------------------------------------------------------------------------------------- baselines
def check_tape():
    d = read_csv(os.path.join(ROOT, 'results', 'tape', 'tape_base_summary.csv'))
    need = ['cora', 'citeseer', 'wikics']      # PubMed: no GPT-4o texts (needs an API, see LATER_larger_datasets_and_api.md)
    ok = [x for x in need if len(d) and ((d.dataset_name == x) & (d.gnn_model_name == 'GCN') & (d.n_seeds >= 4)).any()]
    return len(ok), len(need), 'PubMed excluded: no GPT-4o response texts exist'


def check_stage():
    d = read_csv(os.path.join(ROOT, 'results', 'stage', 'stage_base_summary.csv'))
    ok = [x for x in DATASETS4 if len(d) and ((d.dataset_name == x) & (d.n_seeds >= 4)).any()]
    return len(ok), 4, ''


def check_randfeat():
    d = read_csv(os.path.join(ROOT, 'results', 'random_features', 'random_feature_gnn_results.csv'))
    u = [(a, s) for a in DATASETS4 for s in SEEDS4]
    ok = [(a, s) for a, s in u if len(d) and ((d.dataset_name == a) & (d.seed == s)).any()]
    return len(ok), len(u), ''


def check_llmbp():
    ok = [x for x in DATASETS4 if any(f.startswith(f'{x}_{LLM0}_task_adaptive_last_repo_tuned') for f in os.listdir(os.path.join(ROOT, 'LLM_BP', 'results')))]
    return len(ok), 4, ''


def build_llmbp():
    out = []
    for x in DATASETS4:
        fs = os.listdir(os.path.join(ROOT, 'LLM_BP', 'results'))
        if not any(f.startswith(f'{x}_{LLM0}_task_adaptive_last_repo_tuned') for f in fs):
            out.append((f'python -m LLM_BP.run_llm_bp --dataset {x} --llm_name {LLM0} --seeds 0 1 2 3',
                        {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1'}))
    return out


def check_signif():
    r = os.path.join(ROOT, 'results', 'significance_baselines', 'report.txt')
    ins = [os.path.join(ROOT, 'results', 'tape', 'tape_base_summary.csv'), os.path.join(ROOT, 'results', 'stage', 'stage_base_summary.csv')]
    fresh = mtime(r) >= newest(ins) > 0
    return int(fresh), 1, '' if fresh else 'report missing or older than the TAPE/STAGE results'


# ------------------------------------------------------------------------------------------------------------- AUG paper
def syn_rows(path, ds):
    d = read_csv(path)
    return int((d.dataset == ds).sum()) if len(d) else 0


def check_syn(dss, tag, need):
    p = os.path.join(SEMI, f'syn_final{tag}.csv')
    ok = [x for x in dss if syn_rows(p, x) >= need]
    return len(ok), len(dss), ' '.join(f'{x}:{syn_rows(p, x)}/{need}' for x in dss)


def build_syn(dss, tag, reps, small):
    e = {'SEMI_DATASETS': ','.join(dss), 'SEMI_TAG': tag, 'SEMI_REPS': str(reps), 'SEMI_SMALL': small}
    return [('python -u -m tags_data_augmentation.semi_study.run_syn_study', e)]


def check_semi_verify():
    u = [('semi_v3.csv', x, 324) for x in SMALL2] + [('semi_v3_pubwiki.csv', x, 54) for x in ['pubmed', 'wikics']] \
        + [('quality_final.csv', x, 54) for x in SMALL2] + [('quality_final_pubwiki.csv', x, 36) for x in ['pubmed', 'wikics']]
    ok = [x for f, x, n in u if syn_rows(os.path.join(SEMI, f), x) >= n]
    return len(ok), len(u), ''


def build_semi_verify():
    a = {'SEMI_DATASETS': 'cora,citeseer', 'SEMI_TAG': '', 'SEMI_SMALL': '', 'SEMI_REPS': '3'}
    b = {'SEMI_DATASETS': 'pubmed,wikics', 'SEMI_TAG': '_pubwiki', 'SEMI_SMALL': '1', 'SEMI_REPS': '2'}
    m = 'python -u -m tags_data_augmentation.semi_study.'
    return [(m + 'run_semi_v3', a), (m + 'tune_quality', a), (m + 'precompute_ep', b), (m + 'search_edges', b), (m + 'tune_mode_params', b),
            (m + 'tune_gnn_hp', b), ('call made_research\\made_staged\\run_semi_staged.bat', dict(b, NOPAUSE='1', LORA_SEEDS='none')),
            (m + 'tune_quality', b)]


def check_legacy():
    out = L.py_out(['-m', 'made_research.progress_extra'])
    m = re.search(r'TOTAL \(units\)\s+(\d+)/(\d+)', out)
    return (int(m.group(1)), int(m.group(2)), '') if m else (0, 1, 'progress_extra could not be read')


# ------------------------------------------------------------------------------------------------------------- final refresh
def check_final():
    pairs = [('ensemble_study_summary.csv', 'ensemble_study.csv'), ('diversity_regression.csv', 'diversity_regression_subsets.csv'),
             ('multi_llm_summary.csv', 'multi_llm.csv'), ('struct_views_summary.csv', 'struct_views.csv'),
             ('../../results/paper_tables/main_comparison.csv', 'made_staged_results.csv')]
    ok = [a for a, b in pairs if mtime(os.path.join(RES, a)) >= mtime(os.path.join(RES, b)) > 0]
    return len(ok), len(pairs), ''


def build_final():
    return [('python -W ignore -m made_research.ensemble_study.summarize', {}),
            ('python -W ignore -m made_research.diversity_regression.regress', {}),
            ('python -W ignore -m made_research.multi_llm.analyze', {}),
            ('python -W ignore -m made_research.struct_views.analyze', {}),
            ('python -W ignore -m paper_checklist.make_tables', {})]


def S(**kw):
    return kw


TASKS = [
    S(id='A1', paper='MADE', phase='0 internet', title='Download the weights of Qwen2.5-1.5B, TinyLlama-1.1B and Gemma-2-2B',
      why='Every fine-tuning step loads from local_models/. Without internet later, the multi-LLM study cannot be completed. Gemma-2 is gated: accept the licence and run "huggingface-cli login" once.',
      hours='0.5-1 (about 10 GB)', check=check_weights, build=lambda: [('python -m made_research.multi_llm.prepare_models', {})]),
    S(id='A2', paper='BOTH', phase='0 internet', title='Python packages (lightgbm, statsmodels, ...)', why='The ensemble study uses LightGBM stacking; the regression uses statsmodels.',
      hours='0.1', check=check_libs, build=lambda: [('python -m pip install lightgbm statsmodels scikit-learn scipy pandas huggingface_hub', {})]),
    S(id='A3', paper='BOTH', phase='0 internet', title='Local data of the four datasets and their augmented texts', why='Informational: nothing can be downloaded here automatically.',
      hours='0', check=check_data_local, build=lambda: []),

    S(id='B1', paper='MADE', phase='1 repair', title='CiteSeer/Cora orthogonal adapters that collapsed to chance level: retrain, then discard every stale result',
      why='CiteSeer orthogonal seeds 42 and 44 are at chance (train+val accuracy 0.22). All CiteSeer numbers that used them (D1, MAD-E, ensemble study, regression, struct views, multi-LLM) are stale and are removed (backup) so they are recomputed below. The retry choice uses train+val accuracy only, never test.',
      hours='0.5-1.5', check=check_collapsed, pre=pre_collapsed, finalize=finalize_collapsed, build=build_collapsed),
    S(id='B3a', paper='MADE', phase='1 MAD-E core', title='MAD-E staged (68 members, 6 axes, D1 inside): Cora and CiteSeer, seeds 42-45',
      why='Main table of the MAD-E paper (D1 = init axis, MAD-E = all axes, uniform / screened / learnable heads).',
      hours='1-2 per unit where members are stale (CiteSeer 42 and 44); the rest is cached', 
      check=lambda: check_made(SMALL2), build=lambda: build_made(SMALL2)),
    S(id='B4a', paper='MADE', phase='1 MAD-E core', title='Ensemble-combiner study (voting, weighted, stacking, bagging, boosting, MoE): Cora and CiteSeer',
      why='Shows whether classic ensemble learning beats the uniform/learnable head. CPU only.', hours='0.5-2', 
      check=lambda: check_ens(SMALL2), build=lambda: build_ens(SMALL2)),
    S(id='B5', paper='MADE', phase='1 MAD-E core', title='Diversity regression (does diversity explain ensemble gain after controlling quality and size)',
      why='The analytical contribution of the MAD-E paper. CPU only.', hours='0.2',  check=check_divreg, build=build_divreg),
    S(id='B8', paper='MADE', phase='1 MAD-E core', title='Structural-view study (diversity-selected graph views vs random views)',
      why='Tests the idea that views should be chosen by diversity, not at random.', hours='0.5-1', check=check_struct, build=build_struct),

    S(id='D1', paper='AUG', phase='2 AUG paper', title='Synthetic-embedding augmentation on CiteSeer (and the missing part of Cora)',
      why='Compares generators / sizes / edge rules and D1-D2-MAD-E on synthetic training embeddings. CiteSeer is 43 percent done.',
      hours='3-6', check=lambda: check_syn(SMALL2, '', 189), build=lambda: build_syn(SMALL2, '', 3, '')),
    S(id='D2', paper='AUG', phase='2 AUG paper', title='Synthetic-embedding augmentation on PubMed and WikiCS (reduced grid, 2 repeats)',
      why='The AUG paper must cover all four datasets.', hours='4-8', check=lambda: check_syn(['pubmed', 'wikics'], '_pubwiki', 126),
      build=lambda: build_syn(['pubmed', 'wikics'], '_pubwiki', 2, '1')),
    S(id='D3', paper='AUG', phase='2 AUG paper', title='Semi-supervised augmentation + pseudo-label quality filters: verify all four datasets',
      why='Edge rule, pseudo-label handling, hyper-parameters, final D1/D2/MAD-E, quality filters (all already complete; the task re-runs only a missing piece).',
      hours='0 if complete', check=check_semi_verify, build=build_semi_verify),
    S(id='D0', paper='AUG', phase='2 AUG paper', title='Legacy extra tasks (Cora LoRA replicas, true low-label LoRA + evaluation, staged PubMed/WikiCS repeats)',
      why='Umbrella for run_paper_tasks.bat: everything in made_research.progress_extra must be 100 percent.', hours='0 if complete',
      check=check_legacy, build=lambda: [('call run_paper_tasks.bat', {'NOPAUSE': '1'})]),

    S(id='C1', paper='BOTH', phase='3 baselines', title='TAPE (base LLM + GPT-4o text) with GCN on Cora, CiteSeer, WikiCS',
      why='Comparison with a published method. PubMed has no GPT-4o response texts (an API key would be needed, see LATER file).', hours='0 if complete',
      check=check_tape, build=lambda: [('call scripts\\run_tape_base.bat', {})]),
    S(id='C2', paper='BOTH', phase='3 baselines', title='STAGE (base) on the four datasets', why='Comparison with a published method.', hours='0 if complete',
      check=check_stage, build=lambda: [('call scripts\\run_stage_base.bat', {})]),
    S(id='C3', paper='BOTH', phase='3 baselines', title='Structure-only GNN on random features (4 datasets x 4 seeds)', why='Shows how much the graph alone explains.',
      hours='0.3', check=check_randfeat,
      build=lambda: [('python -m experiments.random_feature_gnn_baseline --datasets ' + ' '.join(DATASETS4) + ' --seeds ' + ' '.join(map(str, SEEDS4)), {})]),
    S(id='C4', paper='BOTH', phase='3 baselines', title='LLM-BP (belief propagation over task-adaptive embeddings) on four datasets', why='Training-free published baseline.',
      hours='0.5-2', check=check_llmbp, build=build_llmbp),
    S(id='C5', paper='BOTH', phase='3 baselines', title='Significance tests of DIVERGE against its comparators', why='McNemar/Holm tests used by the writing guide.',
      hours='0.3', needs=['C1', 'C2'], check=check_signif, build=lambda: [('python -m experiments.significance_vs_baselines', {})]),

    S(id='B6a', paper='MADE', phase='4 heavy GPU', title='Multi-LLM study, supervised protocol: fine-tune Qwen and TinyLlama (5 inits x 4 seeds x 2 datasets)',
      why='Different diversity source (LLM) compared with the init axis. Each unit is about 15 min. Init is the outer loop, so a stopped run is still usable.',
      hours='about 20 (80 LoRA runs)',  check=lambda: check_multi_train('sup'), build=lambda: build_multi_train('sup')),
    S(id='B6b', paper='MADE', phase='4 heavy GPU', title='Multi-LLM study, semi-supervised protocol: fine-tune the four other LLMs (public split)',
      why='Same study on the public low-label split.', hours='about 25 (100 LoRA runs)', 
      check=lambda: check_multi_train('semi'), build=lambda: build_multi_train('semi')),
    S(id='B7', paper='MADE', phase='4 heavy GPU', title='Multi-LLM evaluation (GNN stage) of all pools: D1 per LLM, LLM-diverse pools, mixed 25',
      why='Results table of the multi-LLM study; units computed before all LLMs were cached are recomputed.', hours='1-2',
      pre=pre_multi_eval, check=check_multi_eval, build=build_multi_eval),
    S(id='B2', paper='MADE', phase='4 heavy GPU', title='LoRA fine-tuning of PubMed and WikiCS for seeds 42-45 (llama, 5 inits)',
      why='Today PubMed has only seed 43 and WikiCS only seed 42, so there is no between-seed statistics on the two large datasets.',
      hours='unknown (about 40 LoRA runs; PubMed and WikiCS are 5-10 times larger than Cora)', check=check_lora_big, build=build_lora_big),
    S(id='B3b', paper='MADE', phase='4 heavy GPU', title='MAD-E staged on PubMed and WikiCS, seeds 42-45', why='Main table on the two large datasets.', hours='2-4 per unit',
      check=lambda: check_made(['pubmed', 'wikics']), build=lambda: build_made(['pubmed', 'wikics'])),
    S(id='B4b', paper='MADE', phase='4 heavy GPU', title='Ensemble-combiner study on PubMed and WikiCS', why='Same as B4a.', hours='1-3', 
      check=lambda: check_ens(['pubmed', 'wikics']), build=lambda: build_ens(['pubmed', 'wikics'])),

    S(id='Z1', paper='BOTH', phase='5 final', title='Refresh every summary table (ensemble, regression, multi-LLM, struct views, main comparison)',
      why='Summary CSVs are rebuilt from the final raw results; results/paper_tables/main_comparison.csv has one row per dataset, method and head (mean and std over seeds).',
      hours='0.1', check=check_final, build=build_final),
]
BY_ID = {t['id']: t for t in TASKS}
