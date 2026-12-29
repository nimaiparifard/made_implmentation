"""Edge rules for connecting augmented nodes to the base graph (label-free).  Faithful to tags_data_augmentation/agumented_dataset.py:
  cos      cosine similarity > cos_thr, at most top_k per augmented node; if no neighbour passes the threshold, take the top_k most similar
  ep       trained edge predictor (GNN encoder + MLP decoder trained on the BASE graph edges only) probability > ep_thr, at most top_k, same fallback
  hybrid   intersection of cos and ep (what agumented_dataset.hybrid_edge_prediction_approach does when both are enabled)
  knn      plain top_k most cosine-similar base nodes (the first study)
All return a BOOL matrix [M, N] (augmented node a connected to base node j)."""
import os

import torch
import torch.nn.functional as F


def _select(score, thr, top_k):
    """score [M,N] -> bool [M,N]: top_k per row among entries > thr; rows with no entry above thr fall back to their top_k."""
    k = min(top_k, score.shape[1])
    v, idx = score.topk(k, dim=1)
    ok = v > thr
    ok = ok | (~ok.any(1, keepdim=True))
    sel = torch.zeros_like(score, dtype=torch.bool)
    sel.scatter_(1, idx, ok)
    return sel


def cosine_matrix(embs, N):
    Z = F.normalize(torch.cat([F.normalize(e, dim=1) for e in embs], 1), dim=1)
    return Z[N:] @ Z[:N].T


def _shared_ep_path(task_dir, tag):
    """one file per (dataset, arm, variant, lora seed): the edge predictor does NOT depend on the edge-rule hyper-parameters, so it is trained once
    and shared by every configuration (before: retrained for every configuration = 9 copies on WikiCS, 46 on CiteSeer)."""
    d = os.path.join(os.path.dirname(os.path.dirname(task_dir)), '_shared')
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f'ep_scores_{tag}.pt')


def edge_predictor_scores(task_dir, dataset, embs, N, base_edge_index, tag):
    """[M,N] sigmoid scores of an edge predictor trained on the base graph (shared cache, see _shared_ep_path)."""
    import glob
    import shutil
    path = _shared_ep_path(task_dir, tag)
    if os.path.exists(path):
        return torch.load(path, map_location='cpu')
    legacy = sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(task_dir)), '*', f'ep_scores_{tag}.pt')))
    if legacy:                                                   # reuse an already computed per-configuration copy (same seed, same inputs)
        shutil.copyfile(legacy[0], path)
        return torch.load(path, map_location='cpu')
    import gc
    from tags_data_augmentation.edge_predictor import edge_predictor_train_and_report
    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    X = torch.cat([F.normalize(e, dim=1) for e in embs], 1).to(dev)
    torch.manual_seed(0)
    _, model = edge_predictor_train_and_report(dataset_name=dataset, features=X[:N], decoder_approach_type='mlp', training_strategy='without_splitting',
                                               negative_sampling_ratio=1.0, title='semi-study', does_print_training_process=False)
    model = model.to(dev).eval()
    M = X.shape[0] - N
    out = torch.zeros(M, N)
    with torch.no_grad():
        from gnns.gnn_mtrainer import to_adj_t, use_sparse_adj
        g = base_edge_index.to(dev)
        if use_sparse_adj('auto', 'SAGE', g, X.shape[1]):          # per-edge gather of 10240-dim rows is 16 GB on WikiCS
            g = to_adj_t(g, X.shape[0])
        z = model.encoder(X, g)                                   # augmented nodes are isolated in the encoder graph
        zb, za = z[:N], z[N:]
        step = 8                                                  # a few augmented nodes per decoder call (was one at a time)
        for a in range(0, M, step):
            b = min(a + step, M)
            pa = za[a:b].unsqueeze(1).expand(-1, N, -1).reshape(-1, za.shape[1])
            pb = zb.unsqueeze(0).expand(b - a, -1, -1).reshape(-1, zb.shape[1])
            out[a:b] = torch.sigmoid(model.decoder(pa, pb)).reshape(b - a, N).cpu()
    torch.save(out, path)
    del model, z, zb, za, X
    gc.collect()
    torch.cuda.empty_cache()
    return out


def edge_mask(rule, cos_sim, ep_sc, cos_thr, ep_thr, top_k):
    if rule == 'knn':
        return _select(cos_sim, -2.0, top_k)
    if rule == 'cos':
        return _select(cos_sim, cos_thr, top_k)
    if rule == 'ep':
        return _select(ep_sc, ep_thr, top_k)
    if rule == 'hybrid':
        return _select(cos_sim, cos_thr, top_k) & _select(ep_sc, ep_thr, top_k)
    raise ValueError(rule)
