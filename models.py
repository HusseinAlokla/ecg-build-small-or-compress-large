"""Model definitions.

RefCNN      reference full-precision model (~61.7k params; spec 63,496 ±10 %)
TinyDSCNN   depthwise-separable CNN used for BOTH the distilled tiny model and the
            proposed built-small model (same architecture = cleanest comparison);
            widths chosen to land on the ~32 kB and ~8 kB int8 budgets.

Every model takes (x: [B,IN_CH,252], r: [B,N_RR]) and returns logits [B,4].
All conv/BN pairs sit inside nn.Sequential blocks so quant.fold_bn can merge them.
"""
import copy
import torch
import torch.nn as nn
import config as C


def conv_block(cin, cout, k, pool=2):
    return nn.Sequential(
        nn.Conv1d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm1d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(pool) if pool > 1 else nn.Identity(),
    )


def ds_block(cin, cout, k, pool=2):
    """Depthwise (k) + pointwise (1) separable convolution."""
    return nn.Sequential(
        nn.Conv1d(cin, cin, k, padding=k // 2, groups=cin, bias=False),
        nn.BatchNorm1d(cin),
        nn.ReLU(inplace=True),
        nn.Conv1d(cin, cout, 1, bias=False),
        nn.BatchNorm1d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(pool) if pool > 1 else nn.Identity(),
    )


class BeatNet(nn.Module):
    r"""Shared skeleton (identical for every model; only the conv features differ):

        beat window(s) -> conv features -> GAP --(feature dropout)--+
                                                                     +-> dense head -> logits_beat
        context vector -> context MLP (2 layers) -------------------+
                                     \-> linear -> logits_ctx       (context shortcut)
        logits = logits_beat + logits_ctx

    v4 (27 Nov 2026): the context shortcut and the dropout on the morphology
    features were added because DS1 cross-validation showed the CNN features
    swamping the patient-normalised context features (a 2-layer MLP on the
    context alone beat the full CNN on the held-out DS1 patients).
    """

    def __init__(self, features: nn.Sequential, feat_dim: int, rr_hidden: int, hidden: int):
        super().__init__()
        self.features = features
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.rr = nn.Sequential(nn.Linear(C.N_RR, rr_hidden), nn.ReLU(inplace=True),
                                nn.Linear(rr_hidden, rr_hidden), nn.ReLU(inplace=True))
        self.feat_drop = nn.Dropout(C.FEAT_DROPOUT)
        self.head = nn.Sequential(
            nn.Linear(feat_dim + rr_hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, len(C.CLASSES)),
        )
        self.ctx_out = nn.Linear(rr_hidden, len(C.CLASSES))

    def forward(self, x, r):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        f = self.feat_drop(self.gap(self.features(x)).flatten(1))
        h = self.rr(r)
        return self.head(torch.cat([f, h], dim=1)) + self.ctx_out(h)


class RefCNN(BeatNet):
    def __init__(self, ch=(32, 64, 128), ks=(7, 5, 5), rr_hidden=16, hidden=64):
        feats = nn.Sequential(
            conv_block(C.IN_CH, ch[0], ks[0]),
            conv_block(ch[0], ch[1], ks[1]),
            conv_block(ch[1], ch[2], ks[2]),
        )
        super().__init__(feats, ch[2], rr_hidden, hidden)
        self.cfg = dict(ch=ch, ks=ks, rr_hidden=rr_hidden, hidden=hidden)


class TinyDSCNN(BeatNet):
    def __init__(self, ch=(24, 48, 96, 160), ks=(7, 5, 5, 5), rr_hidden=16, hidden=48):
        layers = [conv_block(C.IN_CH, ch[0], ks[0])]
        for i in range(1, len(ch)):
            layers.append(ds_block(ch[i - 1], ch[i], ks[i]))
        super().__init__(nn.Sequential(*layers), ch[-1], rr_hidden, hidden)
        self.cfg = dict(ch=ch, ks=ks, rr_hidden=rr_hidden, hidden=hidden)


# Widths tuned (see tune_widths() below) so that deployed int8 size sits inside ±10 % of the budget.
TINY_32K = dict(ch=(24, 48, 96, 160), ks=(7, 5, 5, 5), rr_hidden=16, hidden=48)
TINY_8K = dict(ch=(12, 24, 48, 72), ks=(7, 5, 5, 5), rr_hidden=8, hidden=32)


def make(name: str) -> nn.Module:
    if name == "ref":
        return RefCNN()
    if name == "tiny32":
        return TinyDSCNN(**TINY_32K)
    if name == "tiny8":
        return TinyDSCNN(**TINY_8K)
    raise ValueError(name)


# ----------------------------------------------------------------------------
# size accounting (methodology eq. 10)
# ----------------------------------------------------------------------------
def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def deployed_params(model: nn.Module) -> int:
    """Parameters that remain after folding BatchNorm into the preceding conv
    (what an int8 deployment stores): conv weights + bias, linear weights + bias."""
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            n += m.weight.numel() + m.weight.shape[0]      # folded conv always gets a bias
    return n


def size_bytes(model: nn.Module, bits: int = 8) -> float:
    return deployed_params(model) * bits / 8


def within_budget(model: nn.Module, budget: int, bits: int = 8) -> bool:
    return abs(size_bytes(model, bits) - budget) / budget <= C.BUDGET_TOL


def macs_per_beat(model: nn.Module) -> int:
    """Multiply-accumulates for one beat (hooks on conv/linear)."""
    model = copy.deepcopy(model).cpu()      # count on a CPU copy; works whatever device the model is on
    total = [0]

    def hook(m, i, o):
        if isinstance(m, nn.Conv1d):
            cin_per_group = m.in_channels // m.groups
            total[0] += o.numel() * cin_per_group * m.kernel_size[0]
        elif isinstance(m, nn.Linear):
            total[0] += m.in_features * m.out_features
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, C.IN_CH, C.WIN_LEN), torch.zeros(1, C.N_RR))
    for h in hs:
        h.remove()
    return total[0]


def peak_activation_bytes(model: nn.Module, bits: int = 8) -> int:
    """Largest single activation tensor (per beat) – a lower bound on peak RAM."""
    model = copy.deepcopy(model).cpu()
    peak = [0]

    def hook(m, i, o):
        peak[0] = max(peak[0], o.numel() * bits // 8, sum(t.numel() for t in i) * bits // 8)
    hs = [m.register_forward_hook(hook) for m in model.modules()
          if isinstance(m, (nn.Conv1d, nn.Linear, nn.MaxPool1d))]
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, C.IN_CH, C.WIN_LEN), torch.zeros(1, C.N_RR))
    for h in hs:
        h.remove()
    return peak[0]


def summary(model: nn.Module, name: str = "") -> dict:
    return dict(model=name, params=n_params(model), deployed_params=deployed_params(model),
                int8_kB=round(size_bytes(model, 8) / 1000, 2), fp32_kB=round(size_bytes(model, 32) / 1000, 1),
                macs=macs_per_beat(model), peak_act_B=peak_activation_bytes(model))


if __name__ == "__main__":
    for n in ("ref", "tiny32", "tiny8"):
        m = make(n)
        s = summary(m, n)
        b = C.BUDGET_MAIN if n == "tiny32" else C.BUDGET_SMALL
        s["in_budget"] = within_budget(m, b) if n != "ref" else "-"
        print(s)
