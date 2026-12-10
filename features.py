"""Patient-adaptive features (v4 candidates). Everything is causal except the
next-RR terms that the original specification already used.

rr_extra(peaks, fs)      -> (n_beats_all, k) extra RR / rhythm features per annotated beat
template_channel(X, rec) -> (n, 252) beat minus running median of the previous K beats
"""
import numpy as np
import config as C

EXTRA_RR = ["rr_prev_med10", "rr_next_med10", "rr_prev_med50", "rr_prev_minus_med50",
            "irr_rmssd16", "irr_pnn16", "irr_cv16"]


def _running(prev, i, n, fn):
    lo = max(1, i - n)
    seg = prev[lo:i]            # strictly previous intervals (exclude current prev)
    if len(seg) == 0:
        return np.nan
    return fn(seg)


def rr_extra(peaks: np.ndarray, fs: float) -> np.ndarray:
    t = peaks / fs
    n = len(t)
    prev = np.full(n, np.nan)
    nxt = np.full(n, np.nan)
    d = np.clip(np.diff(t), *C.RR_CLIP)
    prev[1:] = d
    nxt[:-1] = d
    out = np.full((n, len(EXTRA_RR)), np.nan, np.float32)
    for i in range(1, n):
        seg10 = prev[max(1, i - 10):i]
        seg50 = prev[max(1, i - 50):i]
        med10 = np.median(seg10) if len(seg10) else prev[i]    # first interval: ratio 1
        med50 = np.median(seg50) if len(seg50) else prev[i]
        # rhythm irregularity of the 16 intervals BEFORE the current beat
        # (the current beat's own prev interval is excluded, so an isolated early
        # beat in a regular rhythm keeps a low irregularity value)
        seg16 = prev[max(1, i - 16):i]
        if len(seg16) >= 3:
            dd = np.diff(seg16)
            rmssd = np.sqrt(np.mean(dd ** 2)) / np.median(seg16)
            pnn = np.mean(np.abs(dd) > 0.05)
            cv = np.std(seg16) / np.mean(seg16)
        else:
            rmssd = pnn = cv = 0.0
        out[i] = [prev[i] / med10, nxt[i] / med10 if np.isfinite(nxt[i]) else 1.0,
                  prev[i] / med50, prev[i] - med50, rmssd, pnn, cv]
    return out


def template_channel(X: np.ndarray, rec: np.ndarray, sample: np.ndarray, K: int = 8) -> np.ndarray:
    """Beat minus the median of the previous K beats of the same record (causal).
    First beat of a record uses itself (difference 0)."""
    D = np.zeros_like(X)
    for r in np.unique(rec):
        idx = np.where(rec == r)[0]
        idx = idx[np.argsort(sample[idx])]
        buf = []
        for j in idx:
            if buf:
                tmpl = np.median(np.stack(buf), 0)
                D[j] = X[j] - tmpl
            buf.append(X[j])
            if len(buf) > K:
                buf.pop(0)
    return D


def template_channel_gated(X, rec, sample, rr_ratio, K: int = 8, gate: float = 0.85) -> np.ndarray:
    """Like template_channel, but a beat ENTERS the template buffer only if it is not
    premature (rr_ratio = prev RR / median of the previous 50 RR >= gate). Runs of
    early beats therefore cannot take over the patient's template. Causal, label-free."""
    D = np.zeros_like(X)
    for r in np.unique(rec):
        idx = np.where(rec == r)[0]
        idx = idx[np.argsort(sample[idx])]
        buf = []
        for j in idx:
            if buf:
                D[j] = X[j] - np.median(np.stack(buf), 0)
            if rr_ratio[j] >= gate or not buf:
                buf.append(X[j])
                if len(buf) > K:
                    buf.pop(0)
    return D


def template_scalars(X, D):
    """Correlation-like summaries: energy of the difference overall, in the
    P-wave region (0.25–0.08 s before R) and in the QRS region."""
    p = slice(0, 60)
    q = slice(75, 110)
    e_all = np.sqrt((D ** 2).mean(1))
    e_p = np.sqrt((D[:, p] ** 2).mean(1))
    e_q = np.sqrt((D[:, q] ** 2).mean(1))
    return np.stack([e_all, e_p, e_q], 1).astype(np.float32)


def add_extra(d: dict, db_dir, fs=C.FS):
    """Attach EXTRA_RR to a cached split by recomputing from the .atr annotations."""
    import wfdb
    beat_syms = set(C.SYMBOL_TO_CLASS) | {"/", "f", "Q", "?"}
    E = np.full((len(d["y"]), len(EXTRA_RR)), np.nan, np.float32)
    for r in np.unique(d["rec"]):
        ann = wfdb.rdann(str(db_dir / str(r)), "atr")
        is_beat = np.array([s in beat_syms for s in ann.symbol])
        peaks = ann.sample[is_beat].astype(np.int64)
        ex = rr_extra(peaks, fs)
        pos = {int(p): k for k, p in enumerate(peaks)}
        for j in np.where(d["rec"] == r)[0]:
            E[j] = ex[pos[int(d["sample"][j])]]
    return E
