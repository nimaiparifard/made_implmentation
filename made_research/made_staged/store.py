"""
On-disk layout of the staged MAD-E pipeline (same idea as made_large_graphs/logits_store.py, one level deeper: one directory per diversity AXIS):

  <root>/<dataset>/<llm>_<protocol>_seed<seed>_rep<rep>/
      <axis>/<member>_logits.pt   {'logits' [N,C] cpu, 'results', 'meta'}
      <axis>/<member>_gnn.pt      {'state_dict', 'recipe', 'hp', 'input_dim', 'num_classes'}   (unless --no_weights)
      _work/                      scratch (copied link-predictor scores, core member cache) - safe to delete

`meta['fingerprint']` (code version + GNN hyper-parameters + embedding cache files + member name) is compared on every run, so stale members
are retrained after re-tuning / re-caching and up-to-date members are skipped.
"""
import glob
import os

import torch

ROOT_DEFAULT = os.path.join('artifacts', 'made_logits')
CODE_VERSION = 'made_staged_v1'
AXES = ['init', 'encoder', 'view', 'propagation', 'input', 'objective']
RESULT_KEYS = ('val', 'test', 'epochs', 'time', 'peak_mb')


def run_dir(dataset, llm, protocol, seed, rep, root=ROOT_DEFAULT):
    return os.path.join(root, dataset, f'{llm}_{protocol}_seed{seed}_rep{rep}')


def axis_dir(run, axis):
    return os.path.join(run, axis)


def logits_path(run, axis, member):
    return os.path.join(run, axis, f'{member}_logits.pt')


def weights_path(run, axis, member):
    return os.path.join(run, axis, f'{member}_gnn.pt')


def _py(v):
    if v is None or isinstance(v, (bool, int, str)):
        return v
    try:
        return float(v)
    except Exception:
        return str(v)


def is_current(path, fingerprint):
    if not os.path.exists(path):
        return False
    try:
        return torch.load(path, map_location='cpu', weights_only=False)['meta'].get('fingerprint') == fingerprint
    except Exception as e:
        print(f'[store] unreadable {path} ({e}); will regenerate')
        return False


def save_member(run, axis, member, logits, results, meta, state_dict=None, recipe=None, hp=None, input_dim=None, num_classes=None):
    os.makedirs(axis_dir(run, axis), exist_ok=True)
    torch.save({'logits': logits.detach().float().cpu(), 'results': {k: _py(results.get(k)) for k in RESULT_KEYS}, 'meta': meta},
               logits_path(run, axis, member))
    if state_dict is not None:
        torch.save({'state_dict': {k: v.detach().cpu() for k, v in state_dict.items()}, 'recipe': recipe, 'hp': {k: _py(v) for k, v in (hp or {}).items()},
                    'input_dim': input_dim, 'num_classes': num_classes}, weights_path(run, axis, member))


def list_members(run, axes=None):
    """{axis: [member names]} of everything exported under `run`."""
    out = {}
    for ax in (axes or AXES):
        files = sorted(glob.glob(os.path.join(axis_dir(run, ax), '*_logits.pt')))
        if files:
            out[ax] = [os.path.basename(f)[:-len('_logits.pt')] for f in files]
    return out


def load_member(run, axis, member, device='cpu'):
    b = torch.load(logits_path(run, axis, member), map_location='cpu', weights_only=False)
    return b['logits'].to(device), b['results'], b['meta']


def load_axes(run, axes=None, device='cpu'):
    """-> (names ['axis/member'], logits [M,N,C] tensor on device, results dict, axis_of list)."""
    names, L, res, ax_of = [], [], {}, []
    for ax, members in list_members(run, axes).items():
        for m in members:
            lg, r, _ = load_member(run, ax, m, device)
            names.append(f'{ax}/{m}')
            L.append(lg)
            res[f'{ax}/{m}'] = r
            ax_of.append(ax)
    if not L:
        raise FileNotFoundError(f'no exported members under {run} (run export_axis first)')
    shapes = {tuple(l.shape) for l in L}
    if len(shapes) != 1:
        raise ValueError(f'logit shapes differ: {shapes}')
    return names, torch.stack(L), res, ax_of
