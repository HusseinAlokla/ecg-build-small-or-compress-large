"""Structured (channel) pruning of the trained reference CNN (methodology eq. 8).

Importance of output channel j of conv layer l = L2 norm of its filter. The same
fraction rho of the lowest-importance channels is removed from every conv layer;
rho is chosen so that the pruned model's int8 size lands inside the budget. The
dense head keeps its width (its input shrinks with the last conv). The pruned
model is then fine-tuned (FINETUNE_EPOCHS at FINETUNE_LR) and quantized like the
other small models.
"""
import copy
import numpy as np
import torch
import torch.nn as nn

import config as C
import models as M


def _param_count(ch, ks=(7, 5, 5), rr_hidden=16, hidden=64):
    c1, c2, c3 = ch
    return (c1 * C.IN_CH * ks[0] + c1) + (c2 * c1 * ks[1] + c2) + (c3 * c2 * ks[2] + c3) + \
           (C.N_RR * rr_hidden + rr_hidden) + (rr_hidden * rr_hidden + rr_hidden) + \
           ((c3 + rr_hidden) * hidden + hidden) + (hidden * 4 + 4) + (rr_hidden * 4 + 4)


def choose_keep_fraction(ref: M.RefCNN, budget_bytes: int):
    ch = ref.cfg["ch"]
    best = None
    for f in np.linspace(0.05, 1.0, 951):
        kept = tuple(max(1, int(round(c * f))) for c in ch)
        n = _param_count(kept, ref.cfg["ks"], ref.cfg["rr_hidden"], ref.cfg["hidden"])
        err = abs(n - budget_bytes)
        if best is None or err < best[0]:
            best = (err, f, kept, n)
    _, f, kept, n = best
    return f, kept, n


@torch.no_grad()
def prune_ref(ref: M.RefCNN, budget_bytes: int = C.BUDGET_MAIN) -> M.RefCNN:
    """Return a smaller RefCNN with the most important channels copied over."""
    f, kept_ch, n = choose_keep_fraction(ref, budget_bytes)
    ref = copy.deepcopy(ref).cpu().eval()
    new = M.RefCNN(ch=kept_ch, ks=ref.cfg["ks"], rr_hidden=ref.cfg["rr_hidden"], hidden=ref.cfg["hidden"])
    prev_keep = torch.arange(C.IN_CH)                  # input channels of conv1
    for blk_old, blk_new, k in zip(ref.features, new.features, kept_ch):
        conv_o, bn_o = blk_old[0], blk_old[1]
        conv_n, bn_n = blk_new[0], blk_new[1]
        imp = conv_o.weight.flatten(1).norm(dim=1)   # eq. 8
        keep = torch.argsort(imp, descending=True)[:k].sort().values
        conv_n.weight.copy_(conv_o.weight[keep][:, prev_keep])
        for a in ("weight", "bias", "running_mean", "running_var"):
            getattr(bn_n, a).copy_(getattr(bn_o, a)[keep])
        prev_keep = keep
    new.rr.load_state_dict(ref.rr.state_dict())
    new.ctx_out.load_state_dict(ref.ctx_out.state_dict())
    fc1_o, fc1_n = ref.head[0], new.head[0]
    feat = len(prev_keep)
    cols = torch.cat([prev_keep, torch.arange(ref.cfg["ch"][-1], ref.cfg["ch"][-1] + ref.cfg["rr_hidden"])])
    fc1_n.weight.copy_(fc1_o.weight[:, cols]); fc1_n.bias.copy_(fc1_o.bias)
    new.head[2].load_state_dict(ref.head[2].state_dict())
    new.prune_info = dict(keep_fraction=float(f), channels=kept_ch, deployed_params=n,
                          rho=round(float(1 - f), 3))
    return new


if __name__ == "__main__":
    r = M.RefCNN()
    p = prune_ref(r)
    print(p.prune_info, M.summary(p, "pruned"), M.within_budget(p, C.BUDGET_MAIN))
    p8 = prune_ref(r, C.BUDGET_SMALL)
    print(p8.prune_info, M.summary(p8, "pruned8"), M.within_budget(p8, C.BUDGET_SMALL))
    x = torch.randn(4, C.IN_CH, 252); rr = torch.randn(4, C.N_RR)
    print(p(x, rr).shape)
