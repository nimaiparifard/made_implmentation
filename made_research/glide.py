"""GLIDE: Graph-Local Dynamic Ensemble.

Idea.  DIVERGE builds a diverse pool and averages it GLOBALLY (same weights for every node).  Dynamic-ensemble-selection
(KNORA, META-DES, local accuracy; Cruz et al. 2018) instead asks, for each query, "which members are competent HERE?",
but defines "here" with nearest neighbours in feature space.  On a graph there is a natural, cheaper and more reliable
region of competence: the node's graph neighbourhood (homophily).  GLIDE therefore

  1. builds a multi-axis diversity library (library.py),
  2. measures every member's competence at every node by DIFFUSING its validation correctness over the graph
     (personalised-PageRank kernel, optionally mixed with an embedding-kNN kernel) with Bayesian shrinkage to the
     member's global validation accuracy,
  3. combines members node-wise (top-k competent members, or softmax of competence),
  4. selects its few hyperparameters by LEAVE-ONE-OUT validation accuracy (a validation node never contributes to its
     own competence), so test labels are never touched.
Only train labels (fitting members) and validation labels (competence + selection) are used.
"""
import itertools

import torch
import torch.nn.functional as F

from made.core import DEV, acc, macro_f1


def ppr_kernel(und, n, alpha):
    """Dense personalised-PageRank kernel alpha * (I - (1-alpha) S)^-1, S = D^-1/2 A D^-1/2 (row-normalised afterwards)."""
    A = torch.zeros(n, n, device=DEV)
    A[und[0], und[1]] = 1
    A[und[1], und[0]] = 1
    d = A.sum(1).clamp(min=1)
    P = A / d[:, None]                                    # random-walk transition
    K = alpha * torch.linalg.inv(torch.eye(n, device=DEV) - (1 - alpha) * P)
    return K                                              # rows sum to ~1


def feat_kernel(emb, val_idx, k=15):
    """Uniform kNN (cosine) weights over the labelled reference nodes; rows sum to 1; a node never selects itself."""
    z = F.normalize(emb.float().to(DEV), dim=1)
    sim = z @ z[val_idx].T
    sim[val_idx, torch.arange(len(val_idx), device=DEV)] = -2
    top = sim.topk(k, dim=1).indices
    K = torch.zeros(sim.shape, device=DEV)
    K.scatter_(1, top, 1.0 / k)
    return K


class Glide:
    def __init__(self, task, logits, ppr_alphas=(0.1, 0.3, 0.5), feat_k=15):
        self.t, self.L = task, logits                     # logits [M,N,C]
        self.va = task.masks[1].nonzero().squeeze(1)
        self.n, self.M = task.n, logits.shape[0]
        y = task.y
        self.correct = (logits.argmax(2) == y[None]).float()            # [M,N]
        self.C = self.correct[:, self.va].T                              # [|val|,M]
        self.g = self.C.mean(0)                                         # global val accuracy per member
        self.Kg = {}
        for a in ppr_alphas:
            K = ppr_kernel(task.und, self.n, a)[:, self.va]            # [N,|val|]
            K = K / (len(self.va) / self.n)                                # typical mass ~ 1
            K[self.va, torch.arange(len(self.va), device=DEV)] = 0     # leave-one-out
            self.Kg[a] = K
        emb = torch.cat([task.embs[i] for i in task.inits], 1)
        self.Kf = feat_kernel(emb, self.va, feat_k)

    def competence(self, alpha, lam, kappa):
        K = lam * self.Kg[alpha] + (1 - lam) * self.Kf                  # [N,|val|]
        mass = K.sum(1, keepdim=True)
        return (K @ self.C + kappa * self.g[None]) / (mass + kappa)    # [N,M]

    def combine(self, comp, mode, par):
        if mode == 'topk':
            k = min(int(par), self.M)
            idx = comp.topk(k, dim=1).indices
            w = torch.zeros_like(comp).scatter_(1, idx, 1.0 / k)
        else:                                                           # softmax with sharpness `par`
            w = F.softmax(par * (comp - comp.mean(1, keepdim=True)), 1)
        return torch.einsum('nm,mnc->nc', w, self.L)

    def evaluate(self, out):
        p = out.argmax(1)
        t = self.t
        return dict(val=acc(p, t.y, t.masks[1]), test=acc(p, t.y, t.masks[2]), f1=macro_f1(p, t.y, t.masks[2], t.C))

    def grid(self, alphas=(0.1, 0.3, 0.5), lams=(0.0, 0.5, 1.0), kappas=(0.25, 1.0, 4.0),
             modes=(('topk', 3), ('topk', 8), ('topk', 20), ('soft', 10), ('soft', 30))):
        rows = []
        for a, lam, kp, (mode, par) in itertools.product(alphas, lams, kappas, modes):
            if lam == 0.0 and a != alphas[0]:
                continue                                              # kernel does not depend on alpha
            out = self.combine(self.competence(a, lam, kp), mode, par)
            rows.append(dict(alpha=a, lam=lam, kappa=kp, mode=mode, par=par, **self.evaluate(out)))
        return rows
