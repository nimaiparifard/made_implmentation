"""Sanity check of the saved `<member>_gnn.pt` files: rebuild the GNN from its recipe, load the weights, recompute the full-graph logits and compare them with
`<member>_logits.pt`.  Implemented for the init / encoder / propagation(APPNP) / input(abtt, fusion) members (graph-only encoders on the original graph).
    python -m made_research.made_staged.verify_weights --dataset_name cora --seed 42"""
import argparse

import torch

from made.core import DEV, build_encoder
from made_research import ideas as I
from made_research.made_staged import store
from made_research.made_staged.export_axis import make_task


def rebuild_logits(task, bundle, name):
    rec, hp = bundle['recipe'], dict(bundle['hp'])
    din, C = bundle['input_dim'], bundle['num_classes']
    ei = I.edge_index(task)
    if rec['kind'] == 'core':
        spec = rec['spec']
        if spec['view'] != 'orig':
            return None
        model, x = build_encoder(spec['enc'], din, C, hp), task.embs[spec['init']].to(DEV)
        fwd = lambda m: m(x, ei)
    elif name.startswith('APPNP'):
        x = task.embs[rec['init']].to(DEV)
        model, fwd = I.APPNPNet(din, hp['hidden_dim'], C, hp['dropout']), (lambda m: m(x, ei))
    elif name.startswith('fusion'):
        x = torch.cat([task.embs[i] for i in task.inits], 1).to(DEV)
        model, fwd = build_encoder('SAGE', din, C, hp), (lambda m: m(x, ei))
    elif name.startswith('abtt2') or name.startswith('ncl') or name.startswith('distill'):
        x = I.abtt(task.embs[rec['init']].to(DEV), 2) if name.startswith('abtt2') else task.embs[rec['init']].to(DEV)
        model, fwd = build_encoder('SAGE', din, C, hp), (lambda m: m(x, ei))
    else:
        return None
    model.load_state_dict(bundle['state_dict'])
    model.to(DEV).eval()
    with torch.no_grad():
        return fwd(model).float().cpu()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset_name', default='cora')
    ap.add_argument('--llm_name', default='llama_3.2_1B')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--rep', type=int, default=0)
    ap.add_argument('--protocol', default='supervised')
    a = ap.parse_args()
    task = make_task(a.dataset_name, a.llm_name, a.seed, a.rep, a.protocol)
    run = store.run_dir(a.dataset_name, a.llm_name, a.protocol, a.seed, a.rep)
    ok = bad = skip = 0
    for ax, ms in store.list_members(run).items():
        for m in ms:
            b = torch.load(store.weights_path(run, ax, m), map_location='cpu', weights_only=False)
            lg = torch.load(store.logits_path(run, ax, m), map_location='cpu', weights_only=False)['logits']
            out = rebuild_logits(task, b, m)
            if out is None:
                skip += 1
                continue
            d = (out - lg).abs().max().item()
            same = (out.argmax(1) == lg.argmax(1)).float().mean().item()
            ok += d < 1e-3
            bad += d >= 1e-3
            print(f'{ax}/{m:28s} max|dlogit| {d:.2e}  same argmax {100 * same:.2f}%')
    print(f'reproduced: {ok}, mismatch: {bad}, not checked (relation/refined/SIGN/ncl-joint): {skip}')
