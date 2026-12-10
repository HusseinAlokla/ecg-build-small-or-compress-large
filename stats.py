"""Phase 1 analysis from the saved predictions (methodology eq. 12–20).

    python stats.py                 # results/core
    python stats.py --dir core_8k

Produces in the results folder:
    table_main.csv       mean ± sd over seeds of Acc, Se/PPV/F1 per class, ΔSe, ΔAcc, hidden loss H
    table_ci.csv         hierarchical-bootstrap 95 % CIs (patients × seeds) for ΔSe_c, ΔAcc, H_c,
                         and for F1_S(proposed) − F1_S(compressed)      [RQ1, RQ2 primary outcomes]
    table_patients.csv   per-patient Se_S / Se_V (patients with ≥10 beats), FA/hour, per model
    table_tests.csv      Wilcoxon signed-rank (paired over patients, seeds averaged) + Holm; Friedman
    table_excl.csv       everything recomputed without records 232 and 213 (robustness)
"""
import argparse
import itertools
import numpy as np
import pandas as pd
from scipy import stats as sps

import config as C
import data

ROUTES = ["ref_ptq8", "ref_qat8", "pruned_int8", "distill_int8", "proposed_int8"]
REF = "ref_fp32"


def load_runs(d):
    runs = {}
    for p in sorted(d.glob("*_s*.npz")):
        name, s = p.stem.rsplit("_s", 1)
        z = np.load(p)
        runs.setdefault(name, {})[int(s)] = dict(pred=z["pred"].astype(int), y=z["y"].astype(int),
                                                 rec=z["rec"], probs=z["probs"])
    return runs


def se_ppv(y, pred, c, mask=None):
    if mask is not None:
        y, pred = y[mask], pred[mask]
    tp = np.sum((y == c) & (pred == c)); fn = np.sum((y == c) & (pred != c)); fp = np.sum((y != c) & (pred == c))
    se = tp / max(tp + fn, 1); ppv = tp / max(tp + fp, 1)
    return se, ppv, 2 * se * ppv / max(se + ppv, 1e-9)


def metrics_for(y, pred, mask=None):
    if mask is not None:
        y, pred = y[mask], pred[mask]
    out = {"acc": float(np.mean(y == pred))}
    for i, c in enumerate(C.CLASSES):
        se, ppv, f1 = se_ppv(y, pred, i)
        out[f"Se_{c}"], out[f"PPV_{c}"], out[f"F1_{c}"] = se, ppv, f1
    return out


# ----------------------------------------------------------------------------
# point estimates (mean ± sd over seeds) with Δ and H relative to ref_fp32
# ----------------------------------------------------------------------------
def main_table(runs, mask=None):
    rows = []
    for name, seeds in runs.items():
        for s, r in seeds.items():
            m = metrics_for(r["y"], r["pred"], mask)
            if REF in runs and s in runs[REF]:
                m0 = metrics_for(runs[REF][s]["y"], runs[REF][s]["pred"], mask)
                m["dAcc"] = m["acc"] - m0["acc"]
                for c in C.CLASSES:
                    m[f"dSe_{c}"] = m[f"Se_{c}"] - m0[f"Se_{c}"]
                    m[f"H_{c}"] = abs(m[f"dSe_{c}"]) - abs(m["dAcc"])           # eq. 14
            rows.append({"model": name, "seed": s, **m})
    df = pd.DataFrame(rows)
    agg = df.groupby("model", sort=False).agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return df, agg.drop(columns=[c for c in agg.columns if c.startswith("seed")])


# ----------------------------------------------------------------------------
# hierarchical bootstrap: resample patients (with replacement) and seeds (eq. 16)
# ----------------------------------------------------------------------------
def bootstrap_ci(runs, stat_fn, R=2000, seed=0, patients=None):
    rng = np.random.default_rng(seed)
    any_run = next(iter(next(iter(runs.values())).values()))
    patients = np.asarray(patients if patients is not None else np.unique(any_run["rec"]))
    rec = any_run["rec"]
    idx_by_p = {p: np.where(rec == p)[0] for p in patients}
    seeds = sorted(next(iter(runs.values())).keys())
    vals = []
    for _ in range(R):
        ps = rng.choice(patients, len(patients), replace=True)
        idx = np.concatenate([idx_by_p[p] for p in ps])
        ss = rng.choice(seeds, len(seeds), replace=True)
        vals.append(stat_fn(idx, ss))
    vals = np.asarray(vals)
    return float(np.nanmean(vals)), float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))


def ci_table(runs, patients=None):
    rows = []
    for m in [k for k in runs if k != REF]:
        for c in ("S", "V", "F"):
            ci = C.CLASS_INDEX[c]

            def d_se(idx, ss, m=m, ci=ci):
                v = []
                for s in ss:
                    a, b = runs[m][s], runs[REF][s]
                    v.append(se_ppv(a["y"][idx], a["pred"][idx], ci)[0] - se_ppv(b["y"][idx], b["pred"][idx], ci)[0])
                return np.mean(v)

            def h(idx, ss, m=m, ci=ci):
                v = []
                for s in ss:
                    a, b = runs[m][s], runs[REF][s]
                    dse = se_ppv(a["y"][idx], a["pred"][idx], ci)[0] - se_ppv(b["y"][idx], b["pred"][idx], ci)[0]
                    dacc = np.mean(a["y"][idx] == a["pred"][idx]) - np.mean(b["y"][idx] == b["pred"][idx])
                    v.append(abs(dse) - abs(dacc))
                return np.mean(v)
            for nm, fn in (("dSe", d_se), ("H", h)):
                mean, lo, hi = bootstrap_ci(runs, fn, patients=patients)
                rows.append(dict(model=m, stat=f"{nm}_{c}", mean=mean, ci_lo=lo, ci_hi=hi,
                                 excludes_zero=(lo > 0) or (hi < 0)))
        # RQ2: F1_S(proposed) − F1_S(m)
        if "proposed_int8" in runs and m != "proposed_int8":
            def d_f1(idx, ss, m=m):
                v = []
                for s in ss:
                    a, b = runs["proposed_int8"][s], runs[m][s]
                    v.append(se_ppv(a["y"][idx], a["pred"][idx], 1)[2] - se_ppv(b["y"][idx], b["pred"][idx], 1)[2])
                return np.mean(v)
            mean, lo, hi = bootstrap_ci(runs, d_f1, patients=patients)
            rows.append(dict(model=m, stat="F1_S_proposed_minus", mean=mean, ci_lo=lo, ci_hi=hi,
                             excludes_zero=(lo > 0) or (hi < 0)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# per-patient (eq. 15) and paired tests (eq. 17, 19)
# ----------------------------------------------------------------------------
def patient_table(runs, hours):
    rows = []
    for m, seeds in runs.items():
        for s, r in seeds.items():
            for p in np.unique(r["rec"]):
                mk = r["rec"] == p
                row = dict(model=m, seed=s, patient=int(p), n=int(mk.sum()))
                for c in ("S", "V", "F"):
                    ci = C.CLASS_INDEX[c]
                    n_c = int(np.sum(r["y"][mk] == ci))
                    row[f"n_{c}"] = n_c
                    row[f"Se_{c}"] = se_ppv(r["y"], r["pred"], ci, mk)[0] if n_c >= C.MIN_BEATS_PER_PATIENT else np.nan
                    fp = np.sum((r["y"][mk] != ci) & (r["pred"][mk] == ci))
                    row[f"FAh_{c}"] = fp / hours[int(p)]
                rows.append(row)
    return pd.DataFrame(rows)


def holm(pvals):
    p = np.asarray(pvals, float); n = len(p)
    order = np.argsort(p); adj = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (n - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def tests_table(pt):
    """Wilcoxon on per-patient Se (seed-averaged) vs ref_fp32, Holm across models per class; Friedman."""
    rows, pv = [], []
    avg = pt.groupby(["model", "patient"]).mean(numeric_only=True).reset_index()
    for c in ("S", "V"):
        base = avg[avg.model == REF].set_index("patient")[f"Se_{c}"].dropna()
        for m in [k for k in avg.model.unique() if k != REF]:
            cur = avg[avg.model == m].set_index("patient")[f"Se_{c}"].dropna()
            common = base.index.intersection(cur.index)
            d = (cur[common] - base[common]).values
            if len(d) >= 5 and np.any(d != 0):
                p = sps.wilcoxon(d, zero_method="wilcox").pvalue
            else:
                p = np.nan
            rows.append(dict(cls=c, model=m, n_patients=len(d), median_diff=float(np.median(d)) if len(d) else np.nan, p=p))
        # Friedman across all routes (+ ref) on the common patients
        mats = []
        names = [REF] + [k for k in avg.model.unique() if k != REF]
        common = None
        for m in names:
            cur = avg[avg.model == m].set_index("patient")[f"Se_{c}"].dropna()
            common = cur.index if common is None else common.intersection(cur.index)
        for m in names:
            mats.append(avg[avg.model == m].set_index("patient").loc[common, f"Se_{c}"].values)
        if len(common) >= 3:
            fr = sps.friedmanchisquare(*mats)
            rows.append(dict(cls=c, model="FRIEDMAN(all)", n_patients=len(common), median_diff=np.nan, p=fr.pvalue))
    df = pd.DataFrame(rows)
    for c in ("S", "V"):
        mk = (df.cls == c) & (df.model != "FRIEDMAN(all)") & df.p.notna()
        df.loc[mk, "p_holm"] = holm(df.loc[mk, "p"].values)
    df["significant_0.05"] = df.get("p_holm", df.p) < 0.05
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="core")
    ap.add_argument("--R", type=int, default=2000)
    a = ap.parse_args()
    d = C.RESULTS_DIR / a.dir
    runs = load_runs(d)
    if REF not in runs:        # 8 kB arm: borrow the reference from the main folder
        runs[REF] = load_runs(C.RESULTS_DIR / "core")[REF]
    if (d / "rec_hours.npy").exists():                       # external database
        rh = np.load(d / "rec_hours.npy")
        hours = {int(k): float(v) for k, v in zip(rh[0], rh[1])}
    else:
        ds2 = data.load("ds2")
        hours = dict(zip(ds2["rec_ids"].tolist(), ds2["rec_hours"].tolist()))

    df, agg = main_table(runs)
    agg.to_csv(d / "table_main.csv"); df.to_csv(d / "table_main_per_seed.csv", index=False)
    print("== main (mean over seeds) ==")
    print(agg[[c for c in agg.columns if c.endswith("_mean") and any(c.startswith(k) for k in ("acc", "Se_S", "PPV_S", "F1_S", "Se_V", "F1_V", "Se_F", "dSe_S", "H_S"))]].round(3).to_string())

    ci = ci_table(runs); ci.to_csv(d / "table_ci.csv", index=False)
    print("\n== bootstrap 95 % CI (RQ1: H_S above 0?  RQ2: F1_S proposed − compressed excludes 0?) ==")
    print(ci[ci.stat.isin(["H_S", "dSe_S", "F1_S_proposed_minus"])].round(3).to_string(index=False))

    pt = patient_table(runs, hours); pt.to_csv(d / "table_patients.csv", index=False)
    te = tests_table(pt); te.to_csv(d / "table_tests.csv", index=False)
    print("\n== Wilcoxon (per-patient Se vs ref_fp32, Holm) and Friedman ==")
    print(te.round(4).to_string(index=False))

    rec = next(iter(runs[REF].values()))["rec"]
    mask = ~np.isin(rec, [232, 213])
    _, agg_x = main_table(runs, mask)
    agg_x.to_csv(d / "table_excl.csv")
    print("\n== without records 232 and 213: Se_S / F1_S / H_S ==")
    print(agg_x[["Se_S_mean", "F1_S_mean", "H_S_mean"]].round(3).to_string())


if __name__ == "__main__":
    main()
