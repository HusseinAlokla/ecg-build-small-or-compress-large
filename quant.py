"""Simulated low-bit quantization (methodology eq. 6–7).

* BatchNorm is folded into the preceding convolution first (what a deployment does).
* Weights: per-output-channel symmetric, b bits  (scale = max|w| / (2^(b-1)-1)).
* Activations: per-tensor asymmetric, b bits, range [alpha, beta] observed on a
  calibration set and then frozen (zero point so that 0 is exactly representable).
  Every Conv1d / Linear output and both network inputs are quantized.
* QAT: the same fake-quant in the forward pass, straight-through estimator in the
  backward pass (gradient 1 inside [alpha, beta], 0 outside).

PTQ:  qm = quantize(model, bits); calibrate(qm, loader)            -> evaluate
QAT:  qm = quantize(model, bits); calibrate(qm, loader); train(qm) -> evaluate
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# BN folding
# ----------------------------------------------------------------------------
def fold_bn(model: nn.Module) -> nn.Module:
    model = copy.deepcopy(model).eval()
    for seq in [m for m in model.modules() if isinstance(m, nn.Sequential)]:
        mods = list(seq)
        for i in range(len(mods) - 1):
            conv, bn = mods[i], mods[i + 1]
            if isinstance(conv, nn.Conv1d) and isinstance(bn, nn.BatchNorm1d):
                g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
                new = nn.Conv1d(conv.in_channels, conv.out_channels, conv.kernel_size,
                                stride=conv.stride, padding=conv.padding, groups=conv.groups, bias=True,
                                device=conv.weight.device)
                new.weight.data = conv.weight.data * g.view(-1, 1, 1)
                b0 = conv.bias.data if conv.bias is not None else torch.zeros_like(bn.running_mean)
                new.bias.data = (b0 - bn.running_mean) * g + bn.bias
                seq[i] = new
                seq[i + 1] = nn.Identity()
    return model


# ----------------------------------------------------------------------------
# fake quantization with STE
# ----------------------------------------------------------------------------
def fq_weight(w: torch.Tensor, bits: int) -> torch.Tensor:
    qmax = 2 ** (bits - 1) - 1
    amax = w.detach().abs().flatten(1).max(1).values.clamp_min(1e-8)
    s = (amax / qmax).view(-1, *([1] * (w.dim() - 1)))
    q = torch.clamp(torch.round(w / s), -qmax, qmax) * s
    return w + (q - w).detach()


def fq_act(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, bits: int) -> torch.Tensor:
    n = 2 ** bits - 1
    lo = torch.minimum(lo, torch.zeros_like(lo))     # 0 must be representable
    hi = torch.maximum(hi, lo + 1e-6)
    s = (hi - lo) / n
    z0 = torch.round(-lo / s)
    xc = torch.clamp(x, lo, hi)                      # STE: gradient 0 outside the range (eq. 7)
    q = (torch.clamp(torch.round(xc / s) + z0, 0, n) - z0) * s
    return xc + (q - xc).detach()


class ActQuant(nn.Module):
    """Per-tensor activation quantizer with an observe (calibration) mode."""

    def __init__(self, bits: int):
        super().__init__()
        self.bits = bits
        self.observe = False
        self.register_buffer("lo", torch.tensor(float("inf")))
        self.register_buffer("hi", torch.tensor(float("-inf")))

    def forward(self, x):
        if self.observe:
            self.lo = torch.minimum(self.lo, x.detach().min())
            self.hi = torch.maximum(self.hi, x.detach().max())
            return x
        return fq_act(x, self.lo, self.hi, self.bits)


class QLayer(nn.Module):
    """Conv1d or Linear with fake-quantized weights and output."""

    def __init__(self, layer: nn.Module, bits: int):
        super().__init__()
        self.layer = layer
        self.bits = bits
        self.out_q = ActQuant(bits)

    def forward(self, x):
        L = self.layer
        w = fq_weight(L.weight, self.bits)
        if isinstance(L, nn.Conv1d):
            y = F.conv1d(x, w, L.bias, L.stride, L.padding, L.dilation, L.groups)
        else:
            y = F.linear(x, w, L.bias)
        return self.out_q(y)


class QuantModel(nn.Module):
    def __init__(self, folded: nn.Module, bits: int):
        super().__init__()
        self.net = folded
        self.bits = bits
        self.in_x = ActQuant(bits)
        self.in_r = ActQuant(bits)
        _replace(self.net, bits)

    def set_observe(self, flag: bool):
        for m in self.modules():
            if isinstance(m, ActQuant):
                m.observe = flag

    def forward(self, x, r):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        return self.net(self.in_x(x), self.in_r(r))


def _replace(module: nn.Module, bits: int):
    for name, child in module.named_children():
        if isinstance(child, (nn.Conv1d, nn.Linear)):
            setattr(module, name, QLayer(child, bits))
        else:
            _replace(child, bits)


# ----------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------
def quantize(model: nn.Module, bits: int = 8) -> QuantModel:
    return QuantModel(fold_bn(model), bits)


@torch.no_grad()
def calibrate(qm: QuantModel, loader, device, max_batches: int = 1_000_000):
    qm.eval().to(device)
    qm.set_observe(True)
    for i, (x, r, _) in enumerate(loader):
        qm(x.to(device), r.to(device))
        if i + 1 >= max_batches:
            break
    qm.set_observe(False)
    return qm


@torch.no_grad()
def integer_weights(qm: QuantModel):
    """Export integer weights + scales (for the integer-only inference check)."""
    out = {}
    for name, m in qm.named_modules():
        if isinstance(m, QLayer):
            w = m.layer.weight.detach()
            qmax = 2 ** (m.bits - 1) - 1
            s = w.abs().flatten(1).max(1).values.clamp_min(1e-8) / qmax
            out[name] = dict(w_int=torch.round(w / s.view(-1, *([1] * (w.dim() - 1)))).to(torch.int32),
                             w_scale=s, bias=m.layer.bias.detach().clone(),
                             out_lo=m.out_q.lo.clone(), out_hi=m.out_q.hi.clone())
    return out


# ----------------------------------------------------------------------------
# integer-only inference check (methodology §7, "is int8 really what runs?")
# ----------------------------------------------------------------------------
def _act_params(aq: "ActQuant"):
    n = 2 ** aq.bits - 1
    lo = torch.minimum(aq.lo, torch.zeros_like(aq.lo))
    hi = torch.maximum(aq.hi, lo + 1e-6)
    s = (hi - lo) / n
    z = torch.round(-lo / s)
    return s.double(), z.double(), n


def _to_codes(x, aq):
    s, z, n = _act_params(aq)
    return torch.clamp(torch.round(x.double() / s) + z, 0, n), s, z


def _qlayer_int(ql: "QLayer", parts):
    """parts: list of (codes, s_in, z_in, column slice or None). Integer accumulation
    per part (int8 weights x (uint8 codes - zero point)), int32 bias, one rescale
    per part (the fixed-point multiplier of a deployment), then requantization."""
    L = ql.layer
    w = L.weight.detach().double()
    qmax = 2 ** (ql.bits - 1) - 1
    sw = (w.abs().flatten(1).max(1).values.clamp_min(1e-8) / qmax)
    wq = torch.clamp(torch.round(w / sw.view(-1, *([1] * (w.dim() - 1)))), -qmax, qmax)
    y = 0.0
    for codes, s_in, z_in, cols in parts:
        xi = codes - z_in                                    # integer-valued
        if isinstance(L, nn.Conv1d):
            acc = F.conv1d(xi, wq, None, L.stride, L.padding, L.dilation, L.groups)   # exact: integers < 2^53
            mult = (s_in * sw).view(1, -1, 1)
        else:
            acc = F.linear(xi, wq[:, cols] if cols is not None else wq)
            mult = (s_in * sw).view(1, -1)
        y = y + acc * mult
    s0 = parts[0][1]
    b_int = torch.round(L.bias.detach().double() / (s0 * sw))  # int32 bias at the first part's scale
    bshape = (1, -1, 1) if isinstance(L, nn.Conv1d) else (1, -1)
    y = y + (b_int * s0 * sw).view(*bshape)
    return _to_codes(y, ql.out_q)


@torch.no_grad()
def integer_forward(qm: "QuantModel", x, r):
    """Pure integer-code pipeline of a calibrated QuantModel; returns logits (dequantized)."""
    net = qm.net
    if x.dim() == 2:
        x = x.unsqueeze(1)
    c, s, z = _to_codes(x, qm.in_x)
    for blk in net.features:
        for m in blk:
            if isinstance(m, QLayer):
                c, s, z = _qlayer_int(m, [(c, s, z, None)])
            elif isinstance(m, nn.ReLU):
                c = torch.maximum(c, z)
            elif isinstance(m, nn.MaxPool1d):
                c = F.max_pool1d(c, m.kernel_size, m.stride)
    cg = torch.round(c.mean(-1))                         # GAP on codes, rounded to an integer code
    sg, zg = s, z
    cr, sr, zr = _to_codes(r, qm.in_r)
    for m in net.rr:                                     # context MLP: Linear, ReLU, Linear, ReLU
        if isinstance(m, QLayer):
            cr, sr, zr = _qlayer_int(m, [(cr, sr, zr, None)])
        elif isinstance(m, nn.ReLU):
            cr = torch.maximum(cr, zr)
    nf = cg.shape[1]
    h0 = net.head[0]
    ch, sh, zh = _qlayer_int(h0, [(cg, sg, zg, slice(0, nf)), (cr, sr, zr, slice(nf, None))])
    ch = torch.maximum(ch, zh)
    co, so, zo = _qlayer_int(net.head[2], [(ch, sh, zh, None)])
    cc, sc, zc = _qlayer_int(net.ctx_out, [(cr, sr, zr, None)])
    return ((co - zo) * so + (cc - zc) * sc).float()     # the two logit vectors are added


@torch.no_grad()
def integer_check(qm: "QuantModel", loader, device="cpu"):
    """Agreement between the simulated (fake-quant) int8 model and integer-only inference."""
    qm = qm.eval().to("cpu")
    a, b, ys = [], [], []
    for x, r, y in loader:
        a.append(qm(x, r).argmax(1)); b.append(integer_forward(qm, x, r).argmax(1)); ys.append(y)
    a, b, ys = torch.cat(a).numpy(), torch.cat(b).numpy(), torch.cat(ys).numpy()
    return dict(agreement=float((a == b).mean()), n=len(a), pred_sim=a, pred_int=b, y=ys)
