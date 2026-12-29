"""
Graph helpers for the noisy-edge detection benchmark: undirected edge lists, synthetic
noise injection, homophily metrics and noisy-edge detection metrics.

Labels are used ONLY here (to build ground truth / report metrics), never by a detector.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.utils import to_undirected


def unique_undirected(edge_index: torch.Tensor) -> torch.Tensor:
    """[2, E] with u < v, no self loops, no duplicates (one column per undirected edge)."""
    ei = to_undirected(edge_index.cpu())
    ei = ei[:, ei[0] < ei[1]]
    num_nodes = int(ei.max().item()) + 1 if ei.numel() else 0
    key = torch.unique(ei[0] * num_nodes + ei[1])
    return torch.stack([key // num_nodes, key % num_nodes])


def inject_noise(und: torch.Tensor, num_nodes: int, y: torch.Tensor, rate: float,
                 kind: str = 'random', seed: int = 0):
    """
    Add `round(rate * E)` new undirected edges that are not already in the graph.

    kind='random'      : uniformly random node pairs (Pro-GNN / RS-GNN style random attack)
    kind='inter_class' : random pairs restricted to different-class endpoints (worst case)

    Returns (noisy_und [2, E'], is_noisy bool [E']); injected edges are appended at the end.
    """
    num_clean = und.shape[1]
    is_noisy = torch.zeros(num_clean, dtype=torch.bool)
    n_add = int(round(rate * num_clean))
    if n_add == 0:
        return und, is_noisy

    rng = np.random.default_rng(seed)
    y = y.cpu().numpy()
    existing = set((und[0] * num_nodes + und[1]).tolist())
    added = []
    while len(added) < n_add:
        need = n_add - len(added)
        u = rng.integers(0, num_nodes, size=need * 3)
        v = rng.integers(0, num_nodes, size=need * 3)
        for a, b in zip(u.tolist(), v.tolist()):
            if a == b:
                continue
            if a > b:
                a, b = b, a
            if kind == 'inter_class' and y[a] == y[b]:
                continue
            key = a * num_nodes + b
            if key in existing:
                continue
            existing.add(key)
            added.append((a, b))
            if len(added) == n_add:
                break
    added = torch.tensor(added, dtype=torch.long).t()
    noisy_und = torch.cat([und, added], dim=1)
    is_noisy = torch.cat([is_noisy, torch.ones(n_add, dtype=torch.bool)])
    return noisy_und, is_noisy


def full_edge_index(und: torch.Tensor) -> torch.Tensor:
    """Both directions of an undirected edge list, as GNN training expects."""
    return torch.cat([und, und.flip(0)], dim=1)


def homophily_metrics(und: torch.Tensor, y: torch.Tensor) -> dict:
    """
    edge_homophily : fraction of edges joining same-class nodes
    node_homophily : mean over nodes of the same-class fraction of their neighbours
    adj_homophily  : class-imbalance corrected homophily (Lim et al., NeurIPS 2021); ~0 for
                     label-independent edges, 1 for perfectly homophilous graphs
    """
    if und.shape[1] == 0:
        return {'edge_homophily': float('nan'), 'node_homophily': float('nan'),
                'adj_homophily': float('nan')}
    y = y.cpu().long()
    src, dst = full_edge_index(und.cpu())
    same = (y[src] == y[dst]).float()
    n, c = y.numel(), int(y.max().item()) + 1

    edge_h = same.mean().item()

    deg = torch.zeros(n).index_add_(0, src, torch.ones_like(same))
    same_cnt = torch.zeros(n).index_add_(0, src, same)
    has_nbr = deg > 0
    node_h = (same_cnt[has_nbr] / deg[has_nbr]).mean().item()

    class_size = torch.bincount(y, minlength=c).float()
    adj = 0.0
    for k in range(c):
        m = y[src] == k
        if m.sum() == 0:
            continue
        h_k = same[m].mean().item()
        adj += max(0.0, h_k - class_size[k].item() / n)
    adj /= max(c - 1, 1)
    return {'edge_homophily': edge_h, 'node_homophily': node_h, 'adj_homophily': adj}


def detection_metrics(noise_score: torch.Tensor, is_noisy: torch.Tensor, removed: torch.Tensor,
                      inter_class: torch.Tensor) -> dict:
    """
    Quality of one detector at one removal budget.

    noise_score : [E] higher = more likely noisy
    is_noisy    : [E] ground truth, injected edges (all False when nothing was injected)
    removed     : [E] bool, edges actually deleted at this budget
    inter_class : [E] bool, endpoints have different labels (label-based notion of noise)
    """
    s = noise_score.cpu().numpy()
    gt = is_noisy.cpu().numpy()
    rem = removed.cpu().numpy()
    ic = inter_class.cpu().numpy()
    out = {}
    if gt.any():
        tp = (rem & gt).sum()
        out['inj_precision'] = tp / max(rem.sum(), 1)
        out['inj_recall'] = tp / gt.sum()
        p, r = out['inj_precision'], out['inj_recall']
        out['inj_f1'] = 2 * p * r / (p + r) if p + r > 0 else 0.0
        out['inj_auroc'] = roc_auc_score(gt, s)
        out['inj_ap'] = average_precision_score(gt, s)
    else:
        out.update({'inj_precision': np.nan, 'inj_recall': np.nan, 'inj_f1': np.nan,
                    'inj_auroc': np.nan, 'inj_ap': np.nan})
    # label-based: is a removed edge actually inter-class?
    if ic.any() and (~ic).any():
        tp = (rem & ic).sum()
        out['inter_precision'] = tp / max(rem.sum(), 1)
        out['inter_recall'] = tp / ic.sum()
        out['inter_auroc'] = roc_auc_score(ic, s)
    else:
        out.update({'inter_precision': np.nan, 'inter_recall': np.nan, 'inter_auroc': np.nan})
    return out
