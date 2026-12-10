"""Step 1 – beat extraction for MIT-BIH (DS1 / DS2) and the external databases.

Usage
    python -c "import data; data.download()"      # MIT-BIH, ~100 MB
    python data.py                                  # builds cache/ds1.npz, cache/ds2.npz
    python data.py --external svdb incartdb         # builds cache/svdb.npz, cache/incartdb.npz

Each .npz holds, per beat:
    X       (n, 252) float32   filtered, per-beat z-scored window, R-peak at index 90
    R       (n, 6)   float32   RR features (raw seconds / ratios; standardised at training time)
    y       (n,)     int8      class index in config.CLASSES
    rec     (n,)     int32     record number
    sample  (n,)     int64     R-peak sample index in the record
    rhythm  (n,)     <U8       rhythm annotation in force at the beat ("(N", "(AFIB", ...)
and per record:
    rec_ids (k,)  int32, rec_hours (k,) float32  (recording length in hours, for FA/hour)
"""
import argparse
import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt, resample_poly

import config as C
import features as FE


# ----------------------------------------------------------------------------
# download
# ----------------------------------------------------------------------------
def download(db: str = "mitdb", tries: int = 5):
    """PhysioNet download with retries (502 errors were seen on 14 Nov)."""
    import time
    out = C.DATA_DIR / db
    out.mkdir(parents=True, exist_ok=True)
    for k in range(tries):
        try:
            wfdb.dl_database(db, str(out))
            print("downloaded", db, "->", out)
            return
        except Exception as e:
            print(f"download {db} failed ({e}); retry {k + 1}/{tries} in 30 s", flush=True)
            time.sleep(30)
    raise RuntimeError(f"could not download {db} from PhysioNet")


# ----------------------------------------------------------------------------
# signal processing
# ----------------------------------------------------------------------------
def bandpass(x: np.ndarray, fs: float) -> np.ndarray:
    sos = butter(C.FILTER_ORDER, C.BAND, btype="band", fs=fs, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)


def pick_channel(sig_names, prefs):
    for p in prefs:
        if p in sig_names:
            return sig_names.index(p)
    return 0


def rr_features(peaks: np.ndarray, fs: float) -> np.ndarray:
    """5 RR features for every peak (NaN for the first/last beat).

    prev, next in seconds; prev/local, next/local with local = mean of the
    previous RR_LOCAL_N prev-intervals (fewer at the start); prev/next.
    """
    t = peaks / fs
    n = len(t)
    prev = np.full(n, np.nan)
    nxt = np.full(n, np.nan)
    d = np.clip(np.diff(t), *C.RR_CLIP)   # gaps in the recording would give RR of minutes
    prev[1:] = d
    nxt[:-1] = d
    local = np.full(n, np.nan)
    long = np.full(n, np.nan)
    cs = np.cumsum(np.nan_to_num(prev))          # prefix sums of prev-RR (prev[0] is NaN -> 0)
    for i in range(1, n):
        lo = max(1, i - C.RR_LOCAL_N)
        local[i] = prev[lo:i + 1].mean()
        lo2 = max(1, i - C.RR_LONG_N)
        long[i] = (cs[i] - cs[lo2 - 1]) / (i - lo2 + 1)
    feats = np.stack([prev, nxt, prev / local, nxt / local, prev / nxt, prev / long], axis=1)
    return feats.astype(np.float32)


def rhythm_per_beat(ann, beat_samples: np.ndarray) -> np.ndarray:
    """Rhythm label ('(N', '(AFIB', ...) in force at each beat sample."""
    starts, labels = [], []
    for s, sym, aux in zip(ann.sample, ann.symbol, ann.aux_note):
        if sym == "+" and aux:
            starts.append(s)
            labels.append(aux.strip("\x00").strip())
    out = np.full(len(beat_samples), "(N", dtype="<U8")
    if not starts:
        return out
    starts = np.asarray(starts)
    idx = np.searchsorted(starts, beat_samples, side="right") - 1
    for i, k in enumerate(idx):
        if k >= 0:
            out[i] = labels[k][:8]
    return out


def extract_record(path: str, rec_id: int, lead_pref, target_fs=C.FS, detect=False, det_stats=None):
    """detect=True (robustness check): R-peaks come from the XQRS detector instead of
    the cardiologist annotations; each detection takes the label of the annotated
    beat within 150 ms (unmatched detections are dropped and counted)."""
    rec = wfdb.rdrecord(path)
    ann = wfdb.rdann(path, "atr")
    ch = pick_channel(rec.sig_name, lead_pref)
    x = rec.p_signal[:, ch].astype(np.float64)
    x = np.nan_to_num(x)
    fs = rec.fs
    peaks_all = ann.sample.astype(np.int64)
    if fs != target_fs:                       # external DBs → 360 Hz
        from math import gcd
        g = gcd(int(target_fs), int(fs))
        x = resample_poly(x, int(target_fs) // g, int(fs) // g)
        peaks_all = np.round(peaks_all * target_fs / fs).astype(np.int64)
        fs = target_fs
    x = bandpass(x, fs)

    # keep only beat annotations (any symbol in the AAMI table, incl. Q-type beats
    # for RR computation; Q beats are dropped from the output below)
    beat_syms = set(C.SYMBOL_TO_CLASS) | {"/", "f", "Q", "?"}
    is_beat = np.array([s in beat_syms for s in ann.symbol])
    peaks = peaks_all[is_beat]
    syms = np.array(ann.symbol)[is_beat]
    if detect:
        from wfdb import processing as wp
        det = wp.xqrs_detect(sig=x, fs=fs, verbose=False)
        det = wp.correct_peaks(x, det, search_radius=int(0.05 * fs), smooth_window_size=int(0.15 * fs),
                               peak_dir="compare")
        det = np.unique(det[det >= 0]).astype(np.int64)
        tol = int(0.15 * fs)
        j = np.searchsorted(peaks, det)
        lab = np.full(len(det), "?", dtype=object)
        matched_ann = set()
        for k, (d_, jj) in enumerate(zip(det, j)):
            cands = [c for c in (jj - 1, jj) if 0 <= c < len(peaks)]
            if not cands:
                continue
            c = min(cands, key=lambda c: abs(peaks[c] - d_))
            if abs(peaks[c] - d_) <= tol and c not in matched_ann:
                lab[k] = syms[c]; matched_ann.add(c)
        if det_stats is not None:
            n_true = int(np.isin(syms, list(C.SYMBOL_TO_CLASS)).sum())
            n_hit = sum(1 for c in matched_ann if syms[c] in C.SYMBOL_TO_CLASS)
            det_stats.append((rec_id, n_true, n_hit, len(det)))
        peaks, syms = det, lab
    rr = rr_features(peaks, fs)
    ex = FE.rr_extra(peaks, fs)               # v4: median baselines + rhythm irregularity
    rhythm = rhythm_per_beat(ann, peaks)

    X, R, E, y, smp, rhy = [], [], [], [], [], []
    n = len(x)
    for i in range(1, len(peaks) - 1):        # first/last beat skipped (no RR)
        s = syms[i]
        if s not in C.SYMBOL_TO_CLASS:
            continue
        p = peaks[i]
        a, b = p - C.WIN_BEFORE, p + C.WIN_AFTER
        if a < 0 or b > n:
            continue
        w = x[a:b]
        sd = w.std()
        if not np.isfinite(sd) or sd < 1e-8:
            continue
        w = (w - w.mean()) / sd
        if not np.all(np.isfinite(rr[i])):
            continue
        X.append(w.astype(np.float32))
        R.append(rr[i])
        E.append(np.nan_to_num(ex[i], nan=0.0))
        y.append(C.CLASS_INDEX[C.SYMBOL_TO_CLASS[s]])
        smp.append(p)
        rhy.append(rhythm[i])
    hours = n / fs / 3600.0
    X = np.asarray(X, np.float32).reshape(-1, C.WIN_LEN)
    smp = np.asarray(smp, np.int64)
    E = np.asarray(E, np.float32).reshape(-1, len(C.MED_FEATURES) + len(C.IRR_FEATURES))
    # v4: beat minus the patient's own template (median of the previous K non-premature beats)
    D = FE.template_channel_gated(X, np.zeros(len(X), np.int32), smp, E[:, 2], K=C.TEMPLATE_K, gate=C.TEMPLATE_GATE)
    return (X, np.asarray(R, np.float32), np.asarray(y, np.int8), smp, np.asarray(rhy, "<U8"), hours, E, D)


def build(records, db_dir, lead_pref, out_path, label="", detect=False):
    Xs, Rs, ys, recs, smps, rhys, ids, hrs, Es, Ds = [], [], [], [], [], [], [], [], [], []
    det_stats = []
    for r in records:
        X, R, y, smp, rhy, hours, E, D = extract_record(str(db_dir / str(r)), r, lead_pref,
                                                        detect=detect, det_stats=det_stats)
        Xs.append(X); Rs.append(R); ys.append(y); smps.append(smp); rhys.append(rhy); Es.append(E); Ds.append(D)
        recs.append(np.full(len(y), int(r), np.int32))
        ids.append(int(r)); hrs.append(hours)
    np.savez_compressed(out_path,
                        X=np.concatenate(Xs), R=np.concatenate(Rs), y=np.concatenate(ys),
                        rec=np.concatenate(recs), sample=np.concatenate(smps),
                        rhythm=np.concatenate(rhys),
                        rec_ids=np.asarray(ids, np.int32), rec_hours=np.asarray(hrs, np.float32),
                        E=np.concatenate(Es), D=np.concatenate(Ds))
    yy = np.concatenate(ys)
    print(f"{label or out_path.name}: {len(yy)} beats  " +
          "  ".join(f"{c} {int((yy == i).sum())}" for i, c in enumerate(C.CLASSES)))
    if detect:
        n_true = sum(t for _, t, _, _ in det_stats); n_hit = sum(h for _, _, h, _ in det_stats)
        n_det = sum(d for _, _, _, d in det_stats)
        print(f"XQRS detection: Se {n_hit / n_true:.4f} ({n_hit}/{n_true} N/S/V/F beats found), "
              f"{n_det} detections in total")
        import json
        (C.CACHE_DIR / (out_path.stem + "_detection.json")).write_text(json.dumps(
            dict(beats=n_true, found=n_hit, detections=n_det, per_record=det_stats), indent=1))


def load_train(raw: bool = False):
    """The training set: DS1, or DS1 + extra databases (config.TRAIN_SETS, v5).
    Record ids do not collide (MIT-BIH 100–234, SVDB 800–894), so patient-grouped
    CV still groups by patient."""
    parts = [load(n, raw=raw) for n in C.TRAIN_SETS]
    if len(parts) == 1:
        return parts[0]
    out = {}
    for k in parts[0]:
        out[k] = np.concatenate([p[k] for p in parts], axis=0)
    return out


def load(name: str, raw: bool = False):
    """Load a cached split. Unless raw=True, X becomes (n, IN_CH, 252) and R the
    context vector (n, N_RR) for the feature groups selected in config.FEATS."""
    d = np.load(C.CACHE_DIR / f"{name}.npz", allow_pickle=False)
    d = {k: d[k] for k in d.files}
    if raw:
        return d
    if ("med" in C.FEATS or "irr" in C.FEATS or "tmpl" in C.FEATS) and "E" not in d:
        raise RuntimeError(f"cache/{name}.npz has no v4 features – rebuild it with data.py")
    n_med = len(C.MED_FEATURES)
    parts = [d["R"]]
    if "med" in C.FEATS:
        parts.append(d["E"][:, :n_med])
    if "irr" in C.FEATS:
        parts.append(d["E"][:, n_med:])
    X = d["X"][:, None, :]
    if "tmpl" in C.FEATS:
        parts.append(FE.template_scalars(d["X"], d["D"]))
        X = np.concatenate([X, d["D"][:, None, :]], axis=1)
        if "dif_only" in C.FEATS:
            X = X[:, 1:2, :]
    R = np.concatenate(parts, axis=1).astype(np.float32)
    if "causal" in C.FEATS:
        names = (C.RR_FEATURES + (C.MED_FEATURES if "med" in C.FEATS else [])
                 + (C.IRR_FEATURES if "irr" in C.FEATS else []) + (C.TMPL_FEATURES if "tmpl" in C.FEATS else []))
        keep = [i for i, f in enumerate(names) if f not in C.NEXT_FEATURES]
        R = R[:, keep]
    assert R.shape[1] == C.N_RR, (R.shape, C.N_RR)
    d["R"] = R
    d["X"] = np.ascontiguousarray(X, dtype=np.float32)
    return d


def build_mitdb():
    db = C.DATA_DIR / "mitdb"
    if not (db / "100.hea").exists():
        download("mitdb")
    build(C.DS1, db, [C.LEAD], C.CACHE_DIR / "ds1.npz", "DS1")
    build(C.DS2, db, [C.LEAD], C.CACHE_DIR / "ds2.npz", "DS2")


def build_external(name: str):
    spec = C.EXTERNAL[name]
    db = C.DATA_DIR / spec["db"]

    def complete():
        heas = list(db.glob("*.hea"))
        return len(heas) >= spec["n_records"] and all(
            h.with_suffix(".dat").exists() and h.with_suffix(".atr").exists() for h in heas)

    if (C.CACHE_DIR / f"{name}.npz").exists() and complete():
        print(f"{name}: cache already built – skipped")
        return
    if not complete():
        download(spec["db"])          # resumes: files already downloaded are kept
        if not complete():
            raise RuntimeError(f"{name}: download incomplete")
    records = sorted(p.stem for p in db.glob("*.hea"))
    records_int = []
    for r in records:
        try:
            records_int.append(int(r))
        except ValueError:          # INCART records are I01..I75
            records_int.append(int(r[1:]))
    # map back to names for file paths
    Xs, Rs, ys, recs, smps, rhys, ids, hrs, Es, Ds = [], [], [], [], [], [], [], [], [], []
    for rname, rid in zip(records, records_int):
        try:
            X, R, y, smp, rhy, hours, E, D = extract_record(str(db / rname), rid, spec["lead_pref"])
        except Exception as e:      # a few SVDB records lack .atr
            print("skip", rname, e)
            continue
        if len(y) == 0:
            print("skip", rname, "no usable beats")
            continue
        Xs.append(X); Rs.append(R); ys.append(y); smps.append(smp); rhys.append(rhy); Es.append(E); Ds.append(D)
        recs.append(np.full(len(y), rid, np.int32)); ids.append(rid); hrs.append(hours)
    np.savez_compressed(C.CACHE_DIR / f"{name}.npz",
                        X=np.concatenate(Xs), R=np.concatenate(Rs), y=np.concatenate(ys),
                        rec=np.concatenate(recs), sample=np.concatenate(smps),
                        rhythm=np.concatenate(rhys),
                        rec_ids=np.asarray(ids, np.int32), rec_hours=np.asarray(hrs, np.float32),
                        E=np.concatenate(Es), D=np.concatenate(Ds))
    yy = np.concatenate(ys)
    print(f"{name}: {len(ids)} records, {len(yy)} beats  " +
          "  ".join(f"{c} {int((yy == i).sum())}" for i, c in enumerate(C.CLASSES)))


def build_detected():
    """DS2 with XQRS-detected R-peaks (robustness check: a device has no annotations)."""
    build(C.DS2, C.DATA_DIR / "mitdb", [C.LEAD], C.CACHE_DIR / "ds2_xqrs.npz", "DS2 (XQRS peaks)", detect=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--external", nargs="*", default=None, help="svdb incartdb")
    ap.add_argument("--detected", action="store_true", help="DS2 with XQRS-detected R-peaks")
    a = ap.parse_args()
    if a.detected:
        build_detected()
    elif a.external is None:
        build_mitdb()
    else:
        failed = []
        for n in a.external:
            try:
                build_external(n)
            except Exception as e:
                print(f"!! {n} not built: {e}", flush=True)
                failed.append(n)
        if failed:
            raise SystemExit(f"external databases not built: {failed} (PhysioNet problem? run again later)")
