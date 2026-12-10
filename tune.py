"""Equal tuning budget: pick the learning rate for each model family from LR_GRID
by patient-grouped 5-fold CV on DS1 (never touches DS2). Writes results/lr.json,
which run_core.py reads.

    python tune.py                 # both families, full grid (3 lr × 5 folds × 2 = 30 runs)
    python tune.py --family tiny --epochs 15
"""
import argparse
import json
import time
import numpy as np
import torch

import config as C
import data
import models as M
import train as T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--family", nargs="*", default=["ref", "tiny"])
    ap.add_argument("--epochs", type=int, default=C.EPOCHS)
    ap.add_argument("--lrs", type=float, nargs="*", default=C.LR_GRID)
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    a = ap.parse_args()
    dev = T.device()
    ds1 = data.load_train()
    folds = T.grouped_folds(ds1["y"], ds1["rec"], seed=0)
    fold_ids = a.folds if a.folds is not None else list(range(len(folds)))
    out = C.RESULTS_DIR / "tune"
    out.mkdir(exist_ok=True)
    log_f = open(out / "tune.log", "a")

    def log(m):
        line = f"[{time.strftime('%H:%M:%S')}] {m}"; print(line, flush=True); log_f.write(line + "\n"); log_f.flush()

    results = {}
    for fam in a.family:
        kind = "ref" if fam == "ref" else "tiny32"
        for lr in a.lrs:
            scores = []
            for k in fold_ids:
                tr, va = folds[k]
                dtr, dva = T.subset(ds1, tr), T.subset(ds1, va)
                scaler = T.RRScaler(dtr["R"])
                w = T.class_weights(dtr["y"])
                T.seed_all(0)
                model = M.make(kind)
                trl = T.make_loader(dtr["X"], dtr["R"], dtr["y"], scaler, shuffle=True, augment=True, seed=k)
                val = T.make_loader(dva["X"], dva["R"], dva["y"], scaler, batch=1024)
                model, hist = T.train(model, trl, None, epochs=a.epochs, lr=lr, weights=w, dev=dev, log=None)
                m = T.evaluate(model, val, dev)
                scores.append(m["selection"])
                log(f"{fam} lr {lr:g} fold {k}: sel(macroF1 S,V) {m['selection']:.3f}  Se_S {m['Se_S']:.2f} Se_V {m['Se_V']:.2f}  "
                    f"val patients {sorted(set(dva['rec'].tolist()))}")
            results[f"{fam}@{lr:g}"] = dict(mean=float(np.mean(scores)), folds=[float(s) for s in scores])
            log(f"{fam} lr {lr:g}: mean {np.mean(scores):.3f} ± {np.std(scores):.3f}")
    json.dump(results, open(out / "tune_results.json", "w"), indent=1)

    best = {}
    for fam in a.family:
        cand = {float(k.split("@")[1]): v["mean"] for k, v in results.items() if k.startswith(fam + "@")}
        best[fam] = max(cand, key=cand.get)
    lr_path = C.RESULTS_DIR / "lr.json"
    old = json.loads(lr_path.read_text()) if lr_path.exists() else {}
    old.update(best)
    lr_path.write_text(json.dumps(old, indent=1))
    log(f"chosen learning rates -> {lr_path}: {old}")


if __name__ == "__main__":
    main()
