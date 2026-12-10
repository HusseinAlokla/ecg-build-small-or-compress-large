"""Phase 2 – recipe claim: ablation on the proposed tiny model only (DS1 -> DS2).

Each configuration removes ONE ingredient of the rare-beat-aware recipe; the
architecture and size stay identical (a removed input group is fed as zeros
after standardisation, a removed template channel as zeros):

    full          beat-minus-own-template channel + all context features, balanced loss (= proposed)
    raw_beat      the raw beat instead of beat-minus-template (template summaries zeroed)
    no_irr        without the 3 rhythm-irregularity features
    no_med        without the 4 median rhythm baselines
    v3_inputs     raw beat + the 6 original RR features only (the v3 recipe)
    no_context    beat-minus-template only, every context feature zeroed
    plain_loss    all inputs, unweighted cross-entropy
    focal_loss    all inputs, class-weighted focal loss

Everything else identical to run_core.py (data, epochs, lr, augmentation, int8 PTQ).

    python run_ablation.py --quick
    python run_ablation.py
    python stats.py --dir ablation
"""
import argparse
import csv
import time
import numpy as np

import config as C
import data
import models as M
import train as T
import run_core as RC

N6, NMED, NIRR = len(C.RR_FEATURES), len(C.MED_FEATURES), len(C.IRR_FEATURES)
GROUP_COLS = {
    "rr6": list(range(0, N6)),
    "med": list(range(N6, N6 + NMED)),
    "irr": list(range(N6 + NMED, N6 + NMED + NIRR)),
    "tmpl": list(range(N6 + NMED + NIRR, N6 + NMED + NIRR + len(C.TMPL_FEATURES))),
}
CONFIGS = {
    "full": dict(drop=[], raw=False, loss="balanced"),
    "raw_beat": dict(drop=["tmpl"], raw=True, loss="balanced"),
    "no_irr": dict(drop=["irr"], raw=False, loss="balanced"),
    "no_med": dict(drop=["med"], raw=False, loss="balanced"),
    "v3_inputs": dict(drop=["med", "irr", "tmpl"], raw=True, loss="balanced"),
    "no_context": dict(drop=["rr6", "med", "irr", "tmpl"], raw=False, loss="balanced"),
    "plain_loss": dict(drop=[], raw=False, loss="plain"),
    "focal_loss": dict(drop=[], raw=False, loss="focal"),
}


def ablate(d, raw_X, scaler, drop, raw):
    """Same input shapes for every configuration (1 channel, N_RR context features)."""
    X = raw_X[:, None, :].copy() if raw else d["X"].copy()
    R = d["R"].copy()
    for g in drop:
        R[:, GROUP_COLS[g]] = scaler.mean[GROUP_COLS[g]]     # standardises to exactly 0
    return X, R


def main():
    assert C.FEATS == ["rr6", "med", "irr", "tmpl", "dif_only"], "run the ablation with the full v4 inputs"
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dev = T.device()
    out_dir = C.RESULTS_DIR / "ablation"
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    log = RC.Logger(out_dir / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log")
    ds1, ds2 = data.load("ds1"), data.load("ds2")
    ds1["rawX"] = data.load("ds1", raw=True)["X"]
    ds2["rawX"] = data.load("ds2", raw=True)["X"]
    epochs = C.EPOCHS
    if a.quick:
        rng = np.random.default_rng(0)
        i1 = np.sort(rng.choice(len(ds1["y"]), 4000, replace=False))
        i2 = np.sort(rng.choice(len(ds2["y"]), 4000, replace=False))
        ds1 = {**T.subset(ds1, i1), "rawX": ds1["rawX"][i1]}
        ds2 = {**T.subset(ds2, i2), "rawX": ds2["rawX"][i2]}
        epochs, a.seeds = 1, a.seeds[:1]
    scaler = T.RRScaler(ds1["R"])
    weights = T.class_weights(ds1["y"])
    rows = []
    for seed in a.seeds:
        calib_idx = np.random.default_rng(seed).choice(len(ds1["y"]), min(C.CALIB_BEATS, len(ds1["y"])), replace=False)
        for cname in a.configs:
            cfg = CONFIGS[cname]
            X1, R1 = ablate(ds1, ds1["rawX"], scaler, cfg["drop"], cfg["raw"])
            X2, R2 = ablate(ds2, ds2["rawX"], scaler, cfg["drop"], cfg["raw"])
            T.seed_all(seed)
            trl = T.make_loader(X1, R1, ds1["y"], scaler, shuffle=True, augment=True, seed=seed)
            tel = T.make_loader(X2, R2, ds2["y"], scaler, batch=1024)
            cal = T.make_loader(X1[calib_idx], R1[calib_idx], ds1["y"][calib_idx], scaler, batch=256)
            model = M.make("tiny32")
            model, _ = T.train(model, trl, epochs=epochs, lr=RC.lr_for("tiny"), weights=weights, dev=dev,
                               log=None, tag=cname, loss_type=cfg["loss"])
            RC.save_run(out_dir, f"abl_{cname}_fp32", seed, T.evaluate(model, tel, dev), ds2, {"bits": 32}, rows, log)
            _, m = RC.quant_eval(model, 8, cal, tel, dev)
            RC.save_run(out_dir, f"abl_{cname}_int8", seed, m, ds2, {"bits": 8}, rows, log)
            with open(out_dir / "summary.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
    log("done")
    RC.print_table(rows, log)


if __name__ == "__main__":
    main()
