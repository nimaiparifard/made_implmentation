"""GPU-memory helpers for the edge predictor (kept out of edge_predictor.py so the model code stays short).

The old code decoded ALL training pairs at once: WikiCS has 863k pairs, so the gathered z_src / z_dst, their concatenation and both hidden layers of
the MLP decoder were kept for back-propagation (several GB), and evaluate() ran the whole encoder twice per epoch (validation and an identical test set).
    decode_chunked   decoder applied to the pairs in chunks; in training each chunk is gradient-checkpointed (recomputed in the backward pass),
                     so the peak memory is one chunk, not all pairs.  Same scores, same gradients.
    snapshot/restore best weights kept as a CPU state_dict instead of a deep copy of the model on the GPU.
"""
import torch
from torch.utils.checkpoint import checkpoint

CHUNK = 1 << 17            # 131072 pairs per decoder call


def decode_chunked(decoder, z, pairs, chunk=CHUNK):
    """scores [P] for pairs [2, P] of node indices into z; checkpointed per chunk while gradients are needed."""
    P = pairs.shape[1]
    if P <= chunk:
        return decoder(z[pairs[0]], z[pairs[1]]).squeeze(-1)
    use_ckpt = torch.is_grad_enabled() and z.requires_grad

    def run(zz, s, d):
        return decoder(zz[s], zz[d]).squeeze(-1)

    outs = []
    for a in range(0, P, chunk):
        s, d = pairs[0, a:a + chunk], pairs[1, a:a + chunk]
        outs.append(checkpoint(run, z, s, d, use_reentrant=False) if use_ckpt else run(z, s, d))
    return torch.cat(outs)


def snapshot(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def restore(model, state):
    model.load_state_dict(state)
    return model
