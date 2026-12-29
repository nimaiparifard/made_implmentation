"""SemiTask: a made.core.Task for the SEMI-SUPERVISED setting (the datasets' public split: Cora 140/500/2068, CiteSeer 120/500/2566)
with or without augmented nodes, so that the DIVERGE-1 / MAD-E / MAD-E machinery of made runs unchanged.

arms
  base     embeddings of the plain semi-supervised LoRA adapters, original graph                      (= DIVERGE-1 as before)
  augLLM   embeddings of the adapters fine-tuned on base+augmented nodes, original graph, base nodes only
  augFull  augLLM embeddings for ALL nodes; augmented nodes are added to the graph (cosine-kNN edges to base nodes, label-free)
           and are TRAINING nodes with their pseudo labels; val/test are the untouched public base nodes

`repeat` only changes GNN seeds; `lora_seed` selects a replica of the LoRA fine-tuning (None = the original single run).
"""
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from made.core import DEV, INITS, MEMBER_DIR, REL_HP, REL_MODELS, Task  # noqa: E402


def _load_emb(path):
    return torch.load(path, weights_only=False, map_location='cpu')


def base_cache_path(ds, llm, init, lora_seed=None):
    """plain semi-supervised (public split) adapter embeddings; lora_seed None = the original single run, else the replica '_seed<s>_split0'."""
    tag = '' if lora_seed is None else f'_seed{lora_seed}_split0'
    return os.path.join(ROOT, 'artifacts', 'cache', f'{llm}_{ds}_seqcls_lora_init-{init}_pool-mean{tag}_semi_supervised.pt')


def aug_cache_path(ds, llm, init, variant):
    tag = f'_{variant}' if variant else ''
    return os.path.join(ROOT, 'artifacts', 'cache', f'{llm}_{ds}_base_and_augmented{tag}_lora_init-{init}_pool-mean.pt')


# ---- optional per-node loss weights (SunGen-style soft re-weighting of pseudo-labelled nodes), used by the patched train_loop below
WEIGHTS = {'w': None}


def _weighted_train_loop(model, fwd, y, masks, hp, seed):
    import time
    from made import core
    tr, va, te = masks
    w = WEIGHTS['w']
    opt = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    best_v, best_t, best, bad, ep = -1.0, 0.0, None, 0, 0
    t0 = time.time()
    for ep in range(1, int(hp['epochs']) + 1):
        model.train(); opt.zero_grad()
        ce = F.cross_entropy(fwd(model)[tr], y[tr], reduction='none')
        loss = (ce * w[tr]).sum() / w[tr].sum() if w is not None else ce.mean()
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            out = fwd(model)
            pred = out.argmax(1)
            v, t = core.acc(pred, y, va), core.acc(pred, y, te)
        if v > best_v:
            best_v, best_t, best, bad = v, t, out.detach().float().clone(), 0
        else:
            bad += 1
            if bad >= int(hp['early_stop']):
                break
    return dict(logits=best.cpu(), val=best_v, test=best_t, epochs=ep, time=time.time() - t0,
                peak_mb=(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0.0)


def install_weighted_loop():
    from made import core
    core.train_loop = _weighted_train_loop
    core.SPARSE_AGG = True            # SAGE / GIN: sparse aggregation instead of an [E, F] message tensor (core.agg_graph; same result, far less VRAM)


def quality_keep(flags, q, aug_labels, base_pred, Zn, sim, ei, y, train_mask, N, C, keep_frac, flex_T, vote_min):
    """extra pseudo-label quality filters (see SemiTask docstring); only the public train labels and the plain base adapters are used."""
    M = aug_labels.shape[0]
    keep = torch.ones(M, dtype=torch.bool)
    if 'flex' in flags:
        pred, mx = q.argmax(1), q.max(1).values
        sigma = torch.stack([((pred == c) & (mx > flex_T)).sum() for c in range(C)]).float()
        beta = sigma / sigma.max().clamp(min=1.0)
        thr = flex_T * (beta / (2.0 - beta))                             # FlexMatch convex mapping: rare / hard classes get a lower threshold
        keep &= (pred == aug_labels) & (mx >= thr[pred])
    if 'vote' in flags:
        votes = (q.argmax(1) == aug_labels).long()
        nn_ = sim.topk(min(10, N), dim=1).indices
        w = torch.zeros(M, C)
        w.scatter_add_(1, base_pred[nn_], torch.gather(sim, 1, nn_).clamp(min=0))
        votes = votes + (w.argmax(1) == aug_labels).long()
        keep &= votes >= vote_min
    if 'smallloss' in flags:
        from torch_geometric.nn import GCNConv
        dev = DEV
        X = Zn.to(dev)
        top = sim.topk(5, dim=1).indices
        src = torch.arange(N, N + M).repeat_interleave(5)
        new = torch.stack([src, top.reshape(-1)])
        E = torch.cat([ei, new, new.flip(0)], 1).to(dev)
        tr = train_mask.nonzero().squeeze(1).to(dev)
        ytr = y[train_mask].to(dev)
        yp = aug_labels.to(dev)
        loss = torch.zeros(M, device=dev)
        for sd in (0, 1):                                                # two peers (co-teaching): average the two losses
            torch.manual_seed(sd)
            c1, c2 = GCNConv(X.shape[1], 64).to(dev), GCNConv(64, C).to(dev)
            opt = torch.optim.Adam(list(c1.parameters()) + list(c2.parameters()), lr=0.01, weight_decay=5e-4)
            for _ in range(150):
                opt.zero_grad()
                out = c2(F.dropout(F.relu(c1(X, E)), 0.5, True), E)
                F.cross_entropy(out[tr], ytr).backward()
                opt.step()
            with torch.no_grad():
                out = c2(F.relu(c1(X, E)), E)
                loss += F.cross_entropy(out[N:], yp, reduction='none') / 2
        loss = loss.cpu()
        sl = torch.zeros(M, dtype=torch.bool)
        for c in range(C):
            idx = (aug_labels == c).nonzero().squeeze(1)
            if len(idx):
                k = max(1, int(round(keep_frac * len(idx))))
                sl[idx[loss[idx].argsort()[:k]]] = True
        keep &= sl
    return keep


class SemiTask(Task):
    """mode (augFull only): '+'-joined flags
         plain    all augmented nodes are labelled training nodes, kNN edges (the first study)
         filter   keep only augmented nodes whose pseudo label AGREES with the independent BASE adapters (and has confidence >= conf_min)
         weight   weight every augmented node's loss by the base adapters' probability of its pseudo label
         consist  connect an augmented node only to nearest base nodes whose (base-predicted, or true for train nodes) label equals its pseudo label
         noedge   augmented nodes are training points only (no edges)
       flex     FlexMatch-style per-class dynamic confidence threshold (flex_T) on the base adapters' probability of the pseudo label
       vote     pseudo label must agree with >= vote_min of 2 independent signals (base-adapter prediction, kNN label of the nearest base nodes);
                NOT a multi-LLM vote (we have one API labeller)
       smallloss RTGNN/co-teaching style: two GCNs trained ONLY on the public labelled nodes; per class keep the keep_frac augmented nodes with the
                smallest loss for their pseudo label
       the quality signals come ONLY from the plain semi-supervised base adapters (never from adapters trained on the pseudo labels,
       never from val/test labels)."""

    def __init__(self, dataset, llm='llama_3.2_1B', arm='base', variant='curated', repeat=0, k_edges=5, inits=INITS, lp_repeats=1,
                 mode='plain', conf_min=0.0, lora_seed=None, edge_rule='knn', cos_thr=0.9, ep_thr=0.7, top_k=None, aug_lambda=1.0, gamma=1.0, hp_file=None, keep_frac=0.7, flex_T=0.9, vote_min=2):
        from structure_refinement.denoise_utils import unique_undirected
        from torch_geometric.utils import to_undirected
        self.dataset, self.llm, self.seed, self.force, self.lp_repeats = dataset, llm, repeat, False, lp_repeats
        self.arm, self.variant, self.k_edges, self.mode, self.lora_seed = arm, variant, k_edges, mode, lora_seed
        self.edge_rule, self.hp_file = edge_rule, hp_file
        top_k = top_k or k_edges
        flags = set(mode.split('+'))
        tag = arm + (f'_{variant}' if arm != 'base' and variant else '') + (f'_k{k_edges}' if arm == 'augFull' else '')
        if arm == 'augFull' and mode != 'plain':
            tag += f'_{mode}' + (f'_c{conf_min}' if conf_min else '')
        if arm == 'augFull' and edge_rule != 'knn':
            tag += f'_E{edge_rule}_c{cos_thr}_e{ep_thr}_k{top_k}'
        if arm == 'augFull' and flags & {'flex', 'vote', 'smallloss'}:
            tag += f'_q{keep_frac}_T{flex_T}_v{vote_min}'
        if arm == 'augFull' and (aug_lambda != 1.0 or gamma != 1.0):
            tag += f'_L{aug_lambda}_g{gamma}'
        if hp_file:
            tag += '_hp' + os.path.basename(hp_file).replace('.json', '')
        if lora_seed is not None:
            tag += f'_lora{lora_seed}'
        self.tag = f'_semi_{tag}'
        self.dir = os.path.join(MEMBER_DIR, 'semi', dataset, llm, tag, f'rep{repeat}')
        os.makedirs(self.dir, exist_ok=True)
        g = torch.load(os.path.join(ROOT, 'datasets', f'{dataset}.pt'), weights_only=False)
        from dataset.dataset_loader import ensure_public_masks
        g = ensure_public_masks(g, dataset)
        ei = to_undirected(g.edge_index).cpu()
        N = g.num_nodes
        self.n_base = N
        self.C = int(g.y.max()) + 1
        self.embs, self.inits = {}, []
        aug_labels, base_prob = None, []
        for i in inits:
            try:
                bd = _load_emb(base_cache_path(dataset, llm, i, lora_seed))
                base_prob.append(F.softmax(bd['logits'].float(), 1))
                if arm == 'base':
                    e = bd['embeddings'].float()
                else:
                    av = f'{variant}_seed{lora_seed}' if (lora_seed is not None and variant) else variant
                    d = _load_emb(aug_cache_path(dataset, llm, i, av))
                    e = d['embeddings'].float()
                    aug_labels = d['labels'][N:].long()
                    if arm == 'augLLM':
                        e = e[:N]
            except FileNotFoundError:
                print(f'[semi] skip init {i}: cache missing')
                continue
            self.embs[i] = e
            self.inits.append(i)
        if not self.inits:
            raise FileNotFoundError(f'no semi-supervised caches for {dataset}/{arm}/{variant}')
        y = g.y.squeeze().long().cpu()
        tr, va, te = g.train_mask.clone().cpu(), g.val_mask.clone().cpu(), g.test_mask.clone().cpu()
        texts = list(g.raw_texts)
        self.node_weights = None
        self.n_aug_kept = 0
        if arm == 'augFull':
            from tags_data_augmentation.agumented_dataset import load_augmented_texts
            old = os.environ.get('TAGS_AUG_VARIANT')
            os.environ['TAGS_AUG_VARIANT'] = variant or ''
            items = load_augmented_texts(dataset)
            if old is None:
                os.environ.pop('TAGS_AUG_VARIANT')
            else:
                os.environ['TAGS_AUG_VARIANT'] = old
            M = aug_labels.shape[0]
            assert M == len(items), (M, len(items))
            texts += ['Title: ' + it['title'] + '\nAbstract: ' + it['abstract'] for it in items]
            keep = torch.ones(M, dtype=torch.bool)
            w_aug = torch.ones(M)
            base_pred, q = None, None
            if flags & {'filter', 'weight', 'consist', 'flex', 'vote', 'smallloss'}:
                # independent quality signal: the PLAIN base adapters (public split, 120-140 labels) applied to the augmented texts
                q = []
                for i in self.inits:
                    p = os.path.join(ROOT, 'artifacts', 'cache', f'{llm}_{dataset}_base_adapter_on_aug_curated_init-{i}.pt')
                    q.append(F.softmax(_load_emb(p)['logits'].float(), 1))
                q = torch.stack(q).mean(0)
                conf = q[torch.arange(M), aug_labels]
                if 'filter' in flags:
                    keep = (q.argmax(1) == aug_labels) & (conf >= conf_min)
                if 'weight' in flags:
                    w_aug = conf.clone() ** gamma
                base_pred = torch.stack(base_prob).mean(0).argmax(1)
                base_pred[g.train_mask.cpu()] = y[g.train_mask.cpu()]
            self.aug_keep = keep
            Zn = F.normalize(torch.cat([F.normalize(self.embs[i], dim=1) for i in self.inits], 1), dim=1)
            sim = Zn[N:] @ Zn[:N].T                                      # [M,N]
            if flags & {'flex', 'vote', 'smallloss'}:
                keep = keep & quality_keep(flags, q, aug_labels, base_pred, Zn, sim, ei, y, g.train_mask.cpu(), N, self.C, keep_frac, flex_T, vote_min)
                self.aug_keep = keep
            if 'noedge' not in flags and k_edges > 0:
                if edge_rule != 'knn':
                    from tags_data_augmentation.semi_study.edge_rules import cosine_matrix, edge_mask, edge_predictor_scores
                    cs = cosine_matrix([self.embs[i] for i in self.inits], N)
                    ep = None
                    if edge_rule in ('ep', 'hybrid'):
                        ep = edge_predictor_scores(self.dir, dataset, [self.embs[i] for i in self.inits], N, ei, f'{dataset}_{arm}_{variant}_{lora_seed}')
                    em = edge_mask(edge_rule, cs, ep, cos_thr, ep_thr, top_k)
                    em &= keep[:, None]
                    if 'consist' in flags:
                        em &= (base_pred[None, :] == aug_labels[:, None])
                    a_idx, b_idx = em.nonzero(as_tuple=True)
                    new = torch.stack([a_idx + N, b_idx])
                elif 'consist' in flags:
                    cand = sim.topk(min(8 * k_edges, N), dim=1).indices      # candidate neighbours; keep the label-consistent ones (<= k)
                    src, dst = [], []
                    for a in range(M):
                        if not keep[a]:
                            continue
                        ok = cand[a][base_pred[cand[a]] == aug_labels[a]][:k_edges]
                        src += [N + a] * len(ok)
                        dst += ok.tolist()
                    new = torch.tensor([src, dst], dtype=torch.long) if src else torch.zeros(2, 0, dtype=torch.long)
                else:
                    top = sim.topk(k_edges, dim=1).indices
                    src = torch.arange(N, N + M).repeat_interleave(k_edges)
                    new = torch.stack([src, top.reshape(-1)])
                    new = new[:, keep[(new[0] - N)]]
                ei = torch.cat([ei, new, new.flip(0)], 1)
            y = torch.cat([y, aug_labels])
            z = torch.zeros(M, dtype=torch.bool)
            tr, va, te = torch.cat([tr, keep]), torch.cat([va, z]), torch.cat([te, z])
            if 'weight' in flags or aug_lambda != 1.0:
                self.node_weights = torch.cat([torch.ones(N), aug_lambda * w_aug])
            self.n_aug_kept = int(keep.sum())
        self.n = y.shape[0]
        self.y = y.to(DEV)
        self.masks = tuple(m.to(DEV) for m in (tr, va, te))
        self.und = unique_undirected(ei)
        self.texts = texts
        self.data = SimpleNamespace(x=None, y=y, edge_index=ei)
        self._noise, self._scores, self._hp = {}, {}, {}
        self.aug_dataset = SimpleNamespace(train_mask=self.masks[0], val_mask=self.masks[1], test_mask=self.masks[2], y=self.y)
        install_weighted_loop()
        WEIGHTS['w'] = self.node_weights.to(DEV) if self.node_weights is not None else None

    # semi-supervised GNN hyper-parameters (gnn_hyperparameters/<ds>_semi_supervised*.json); supervised-tuned stage files are NOT used
    def hp(self, enc):
        if enc in self._hp:
            return self._hp[enc]
        if enc in REL_MODELS:
            hp = dict(REL_HP)
        else:
            from gnns.gnn_mtrainer import set_mgnn_cfg
            cfg = set_mgnn_cfg(self.dataset, supervised=False, seed=None, llm_name=self.llm,
                               gnn_model_name={'MLP': 'SAGE', 'RevGAT': 'GAT'}.get(enc, enc))
            hp = dict(hidden_dim=cfg.hidden_dim, num_layers=cfg.num_layers, dropout=cfg.dropout, lr=cfg.lr, weight_decay=cfg.weight_decay,
                      epochs=cfg.epochs, early_stop=cfg.early_stop, batch_norm=int(cfg.batch_norm))
            hp['source'] = os.path.basename(cfg.hp_source)
            if self.hp_file:                                   # validation-tuned hyper-parameters for this arm (tune_gnn_hp.py)
                import json
                hp.update(json.load(open(self.hp_file))['best'])
                hp['source'] = os.path.basename(self.hp_file)
        self._hp[enc] = hp
        return hp


def ensemble_val(task, logits_list, approaches=('uniform', 'learnable')):
    """Adaptive DIVERGE ensemble heads on precomputed logits, selected on VALIDATION, public split (supervised=False)."""
    import contextlib
    import io
    import json
    from ensemble.ensemble_gnns_learning import tune_ensemble_hyperparameter
    out = {}
    for ea in approaches:
        with contextlib.redirect_stdout(io.StringIO()):
            res, params, _ = tune_ensemble_hyperparameter(
                task.dataset, None, None, modified_datasets_list=[task.aug_dataset] if task.n != task.n_base else None,
                does_report_training_process=False, ensemble_approaches=ea, reporter=None, llm_name=task.llm, peft_type='lora',
                visualize_best=False, predictions_list=list(logits_list), supervised=False, seed=None, select_split='val')
        out[ea] = dict(test=res['test']['accuracy'], val=res['val']['accuracy'], f1=res['test']['macro_f1'], params=json.dumps(params))
    return out
