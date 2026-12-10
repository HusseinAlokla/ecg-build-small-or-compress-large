"""RQ4 – from beats to alarms. Level 2 is identical for every model and is applied
to the saved beat predictions of results/<dir>/*.npz.

Windows: W beats (default 30) sliding by STRIDE beats (default 10), per record.
Window features: RR irregularity (sd of RR, root-mean-square of successive
differences, fraction of |ΔRR| > 50 ms) + Level-1 outputs (fraction S, fraction V,
longest consecutive V run).

AF alarm   : logistic regression fitted on DS1 windows with TRUE beat labels
             (so the alarm layer never sees a compressed model), then applied to each
             model's PREDICTED labels on DS2. Truth = majority of beats in (AFIB/(AFL.
             Metrics: window Se / PPV, episode Se (an AF episode counts as detected
             if any overlapping window fires), false alarms per hour.
S burden   : predicted vs true S beats per hour per patient; MAE and the accuracy of
             flagging patients above S_BURDEN_THRESHOLD S/h.
VT alarm   : run of >= 3 consecutive V beats (predicted vs true); run-level Se and
             false runs per hour.

    python alarms.py                 # results/core → results/core/table_alarms.csv
"""
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

import config as C
import data

# v4 AF layer (27 Nov 2026), fixed from standard AF-detection practice, not tuned on DS2:
# 60-beat windows; RR irregularity computed only on intervals between two beats the
# beat classifier calls N (ectopic beats removed first, as Holter AF detectors do);
# an alarm needs PERSIST consecutive firing windows (~30 s of sustained irregularity).
W, STRIDE = 60, 10
PERSIST = 3
AF_RHYTHMS = ("(AFIB", "(AFL")
S_BURDEN_THRESHOLD = 30.0      # S beats per hour (excess supraventricular ectopy; verify citation)
VT_RUN = 3


def windows_for_record(rr_prev, labels, rhythm):
    """Yield (features, af_truth) per window. labels = beat class indices."""
    n = len(labels)
    feats, truth, spans = [], [], []
    for a in range(0, max(n - W + 1, 1), STRIDE):
        b = min(a + W, n)
        rr_all = rr_prev[a:b]
        lab = labels[a:b]
        nn_mask = np.ones(len(lab), bool)                  # interval ending at beat i is N-N if beats i-1, i are N
        nn_mask[1:] = (lab[1:] == 0) & (lab[:-1] == 0)
        nn_mask[0] = lab[0] == 0
        rr = rr_all[nn_mask] if nn_mask.sum() >= 8 else rr_all
        d = np.diff(rr)
        v = (lab == C.CLASS_INDEX["V"]).astype(int)
        runs = np.diff(np.concatenate([[0], v, [0]]))
        starts, ends = np.where(runs == 1)[0], np.where(runs == -1)[0]
        longest_v = int((ends - starts).max()) if len(starts) else 0
        mrr = max(rr.mean(), 1e-3)
        feats.append([rr.std() / mrr, (np.sqrt(np.mean(d ** 2)) if len(d) else 0) / mrr,
                      np.mean(np.abs(d) > 0.05) if len(d) else 0,
                      np.mean(np.abs(d) / mrr > 0.1) if len(d) else 0,
                      np.mean(lab == C.CLASS_INDEX["S"]), np.mean(lab == C.CLASS_INDEX["V"]), longest_v])
        truth.append(np.mean(np.isin(rhythm[a:b], AF_RHYTHMS)) > 0.5)
        spans.append((a, b))
    return np.asarray(feats, float), np.asarray(truth, bool), spans


def build_windows(d, labels_by_rec):
    X, Y, REC, SP = [], [], [], []
    for r in d["rec_ids"]:
        m = d["rec"] == r
        order = np.argsort(d["sample"][m])
        rr = d["R"][m][order, 0]
        rhy = d["rhythm"][m][order]
        lab = labels_by_rec(r)[order]
        f, t, sp = windows_for_record(rr, lab, rhy)
        X.append(f); Y.append(t); REC.append(np.full(len(t), r)); SP += [(r,) + s for s in sp]
    return np.concatenate(X), np.concatenate(Y), np.concatenate(REC), SP


def persist(fire, rec):
    """Keep only firing runs of >= PERSIST consecutive windows within a record."""
    out = np.zeros_like(fire)
    for r in np.unique(rec):
        idx = np.where(rec == r)[0]
        f = fire[idx]
        for s, e in episodes(f):
            if e - s >= PERSIST:
                out[idx[s:e]] = True
    return out


def episodes(flags):
    runs = np.diff(np.concatenate([[0], flags.astype(int), [0]]))
    return list(zip(np.where(runs == 1)[0], np.where(runs == -1)[0]))


def v_runs(lab):
    v = (lab == C.CLASS_INDEX["V"]).astype(int)
    return [(s, e) for s, e in episodes(v) if e - s >= VT_RUN]


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def evaluate_model(pred, d, clf, hours):
    """pred: predicted class per beat, aligned with d (DS2 arrays)."""
    rows = {}
    # ---- AF ----
    X, Yt, REC, SP = build_windows(d, lambda r: pred[d["rec"] == r])
    fire = persist(clf.predict(X).astype(bool), REC)
    tp = np.sum(fire & Yt); fp = np.sum(fire & ~Yt); fn = np.sum(~fire & Yt)
    rows["AF_win_Se"] = tp / max(tp + fn, 1); rows["AF_win_PPV"] = tp / max(tp + fp, 1)
    ep_det, ep_tot, fa = 0, 0, 0
    for r in d["rec_ids"]:
        m = REC == r
        for s, e in episodes(Yt[m]):
            ep_tot += 1; ep_det += bool(fire[m][s:e].any())
        for s, e in episodes(fire[m]):
            if not Yt[m][s:e].any():
                fa += 1
    rows["AF_episode_Se"] = ep_det / max(ep_tot, 1); rows["AF_episodes"] = ep_tot
    rows["AF_FA_per_h"] = fa / sum(hours.values())
    # ---- S burden ----
    err, flags_ok, n_p = [], 0, 0
    for r in d["rec_ids"]:
        m = d["rec"] == r
        true_h = np.sum(d["y"][m] == 1) / hours[r]; pred_h = np.sum(pred[m] == 1) / hours[r]
        err.append(abs(pred_h - true_h)); flags_ok += (true_h > S_BURDEN_THRESHOLD) == (pred_h > S_BURDEN_THRESHOLD); n_p += 1
    rows["Sburden_MAE_per_h"] = float(np.mean(err)); rows["Sburden_flag_acc"] = flags_ok / n_p
    # ---- VT runs ----
    det, tot, false_runs = 0, 0, 0
    for r in d["rec_ids"]:
        m = d["rec"] == r
        order = np.argsort(d["sample"][m])
        tr, pr = v_runs(d["y"][m][order]), v_runs(pred[m][order])
        tot += len(tr); det += sum(any(overlap(t, p) for p in pr) for t in tr)
        false_runs += sum(not any(overlap(p, t) for t in tr) for p in pr)
    rows["VT_run_Se"] = det / max(tot, 1); rows["VT_runs"] = tot; rows["VT_false_runs_per_h"] = false_runs / sum(hours.values())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="core")
    a = ap.parse_args()
    d1, d2 = data.load("ds1"), data.load("ds2")
    hours = dict(zip(d2["rec_ids"].tolist(), d2["rec_hours"].tolist()))
    # AF classifier on DS1 with true labels
    X1, Y1, _, _ = build_windows(d1, lambda r: d1["y"][d1["rec"] == r].astype(int))
    clf = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)).fit(X1, Y1)
    print(f"AF windows DS1: {len(Y1)} ({Y1.sum()} AF)  train acc {clf.score(X1, Y1):.3f}")
    # upper bound: DS2 with TRUE beat labels (what a perfect beat classifier would give)
    rows = [{"model": "oracle_true_labels", "seed": -1, **evaluate_model(d2["y"].astype(int), d2, clf, hours)}]
    res = C.RESULTS_DIR / a.dir
    for p in sorted(res.glob("*_s*.npz")):
        name, s = p.stem.rsplit("_s", 1)
        z = np.load(p)
        assert np.array_equal(z["rec"], d2["rec"]), "prediction file not aligned with ds2.npz"
        rows.append({"model": name, "seed": int(s), **evaluate_model(z["pred"].astype(int), d2, clf, hours)})
    df = pd.DataFrame(rows)
    df.to_csv(res / "table_alarms_per_seed.csv", index=False)
    agg = df.groupby("model", sort=False).agg(["mean", "std"]).drop(columns="seed")
    agg.columns = [f"{x}_{y}" for x, y in agg.columns]
    agg.to_csv(res / "table_alarms.csv")
    with pd.option_context("display.width", 250):
        print(agg[[c for c in agg.columns if c.endswith("_mean")]].round(3).to_string())


if __name__ == "__main__":
    main()
