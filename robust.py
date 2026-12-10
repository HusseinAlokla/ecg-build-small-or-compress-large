"""Robustness checks on the saved v4 models (no retraining), methodology §7.

    python data.py --detected        # once: DS2 with XQRS-detected R-peaks -> cache/ds2_xqrs.npz
    python robust.py                 # -> results_<RUN>/robust/*.csv

1. detected R-peaks : every deployed model evaluated on DS2 built from XQRS detections
                      instead of the cardiologist's R-peak annotations.
2. PTQ calibration  : int8 models re-calibrated on a class-BALANCED set of 1,000 DS1
                      beats (250 per class) instead of the natural (random) set.
3. integer-only     : agreement between the simulated int8 model and a pure
                      integer-code inference of the same model, and the metrics of the
                      integer pipeline.
(The causal-input check is a separate training run: see run_all.py.)
"""
import argparse
import numpy as np
import pandas as pd

import config as C
import data
import quant as Q
import train as T
import external as EX

INT8 = ["ref_ptq8", "pruned_int8", "distill_int8", "proposed_int8"]


def row(name, seed, check, m):
    return {"check": check, "model": name, "seed": seed,
            **{k: v for k, v in m.items() if not k.startswith("_") and k != "cm"}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    ap.add_argument("--skip", nargs="*", default=[], help="detected calib integer")
    a = ap.parse_args()
    dev = T.device()
    out = C.RESULTS_DIR / "robust"
    out.mkdir(parents=True, exist_ok=True)
    ds1, ds2 = data.load_train(), data.load("ds2")
    scaler = T.RRScaler(ds1["R"])
    test = T.make_loader(ds2["X"], ds2["R"], ds2["y"], scaler, batch=1024)
    have_det = (C.CACHE_DIR / "ds2_xqrs.npz").exists() and "detected" not in a.skip
    if have_det:
        dsd = data.load("ds2_xqrs")
        det_loader = T.make_loader(dsd["X"], dsd["R"], dsd["y"], scaler, batch=1024)
    else:
        print("no cache/ds2_xqrs.npz (run: python data.py --detected) -> detected-peak check skipped")
    rows = []
    for seed in a.seeds:
        models = EX.build_models(seed, ds1, scaler, dev, 32)
        # 1. detected R-peaks
        if have_det:
            for name, mdl in models.items():
                m = T.evaluate(mdl, det_loader, dev)
                rows.append(row(name, seed, "detected_peaks", m))
                print(f"s{seed} detected  {name:14s} Se_S {m['Se_S']:.3f} PPV_S {m['PPV_S']:.3f} Se_V {m['Se_V']:.3f}", flush=True)
        # 2. calibration natural vs balanced
        if "calib" not in a.skip:
            rng = np.random.default_rng(seed)
            per = C.CALIB_BEATS // len(C.CLASSES)
            bal = np.concatenate([rng.choice(np.where(ds1["y"] == c)[0], per, replace=(ds1["y"] == c).sum() < per)
                                  for c in range(len(C.CLASSES))])
            cal_b = T.make_loader(ds1["X"][bal], ds1["R"][bal], ds1["y"][bal], scaler, batch=256)
            for name in INT8:
                base = models[name]
                rows.append(row(name, seed, "calib_natural", T.evaluate(base, test, dev)))
                qm = Q.quantize(_fp32_of(models, name), 8)
                Q.calibrate(qm, cal_b, dev)
                m = T.evaluate(qm, test, dev)
                rows.append(row(name, seed, "calib_balanced", m))
                print(f"s{seed} calib-bal {name:14s} Se_S {m['Se_S']:.3f} PPV_S {m['PPV_S']:.3f} Se_V {m['Se_V']:.3f}", flush=True)
        # 3. integer-only inference
        if "integer" not in a.skip:
            for name in INT8 + ["ref_qat8"]:
                r = Q.integer_check(models[name], test)
                m = T.metrics(r["y"], r["pred_int"])
                m["agreement_with_simulated"] = r["agreement"]
                rows.append(row(name, seed, "integer_only", m))
                print(f"s{seed} integer   {name:14s} agreement {r['agreement']:.4f}  Se_S {m['Se_S']:.3f}", flush=True)
        pd.DataFrame(rows).to_csv(out / "robust_per_seed.csv", index=False)
    df = pd.DataFrame(rows)
    cols = [c for c in ["acc", "Se_S", "PPV_S", "F1_S", "Se_V", "PPV_V", "F1_V", "agreement_with_simulated"] if c in df]
    agg = df.groupby(["check", "model"])[cols].agg(["mean", "std"])
    agg.columns = [f"{x}_{y}" for x, y in agg.columns]
    agg.to_csv(out / "robust_summary.csv")
    with pd.option_context("display.width", 250):
        print(agg[[c for c in agg.columns if c.endswith("_mean")]].round(4).to_string())


def _fp32_of(models, name):
    """The FP32 model an int8 variant was made from (ref_ptq8 -> ref_fp32, ...)."""
    if name == "ref_ptq8":
        return models["ref_fp32"]
    if name == "pruned_int8":
        return models["pruned_fp32"]
    return models[name.replace("_int8", "_fp32")]


if __name__ == "__main__":
    main()
