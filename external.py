"""Phase 3 – external databases without retraining (RQ3).

    python data.py --external svdb incartdb      # once (downloads ~ 200 MB)
    python external.py                            # evaluates every checkpoint on both
    python stats.py --dir external_svdb           # same tables as DS2

Models are rebuilt exactly as in run_core.py from the saved FP32 checkpoints
(reference, pruned-fine-tuned, distilled, proposed); int8 versions are re-made by
PTQ with the same DS1 calibration beats (same seed), so the external test sees the
identical deployed model. RR scaling uses the DS1 statistics (no adaptation).
Spearman rho between the DS2 ranking and the external ranking is printed (eq. 20).
"""
import argparse
import numpy as np
import pandas as pd
import torch
from scipy import stats as sps

import config as C
import data
import models as M
import quant as Q
import prune as P
import train as T
import run_core as RC


def build_models(seed, ds1, scaler, dev, budget_kb=32):
    """Return {name: model} for one seed, rebuilt from checkpoints."""
    budget = C.BUDGET_MAIN if budget_kb == 32 else C.BUDGET_SMALL
    tiny_kind = "tiny32" if budget_kb == 32 else "tiny8"
    calib_idx = np.random.default_rng(seed).choice(len(ds1["y"]), C.CALIB_BEATS, replace=False)
    calib = T.make_loader(ds1["X"][calib_idx], ds1["R"][calib_idx], ds1["y"][calib_idx], scaler, batch=256)

    def ptq(m):
        qm = Q.quantize(m, 8); Q.calibrate(qm, calib, dev); return qm

    out = {}
    ref = M.make("ref"); ref.load_state_dict(torch.load(C.CKPT_DIR / f"ref_s{seed}.pt", map_location="cpu"))
    if budget_kb == 32:
        out["ref_fp32"] = ref
        out["ref_ptq8"] = ptq(ref)
        qat = Q.quantize(ref, 8)
        qat.load_state_dict(torch.load(C.CKPT_DIR / f"ref_qat8_s{seed}.pt", map_location="cpu"))
        out["ref_qat8"] = qat
    pr = P.prune_ref(ref, budget)
    pr.load_state_dict(torch.load(C.CKPT_DIR / f"pruned{budget_kb}_s{seed}.pt", map_location="cpu"))
    out["pruned_fp32"] = pr
    out["pruned_int8"] = ptq(pr)
    for nm in ("distill", "proposed"):
        m = M.make(tiny_kind); m.load_state_dict(torch.load(C.CKPT_DIR / f"{nm}{budget_kb}_s{seed}.pt", map_location="cpu"))
        out[f"{nm}_fp32"] = m
        out[f"{nm}_int8"] = ptq(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dbs", nargs="*", default=["svdb", "incartdb"])
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    ap.add_argument("--budget", type=int, default=32)
    a = ap.parse_args()
    dev = T.device()
    ds1 = data.load_train()
    scaler = T.RRScaler(ds1["R"])
    ds2_summary = pd.read_csv(C.RESULTS_DIR / ("core" if a.budget == 32 else "core_8k") / "summary.csv")
    ds2_rank = ds2_summary.groupby("model")["F1_S"].mean()

    for db in a.dbs:
        if db in C.TRAIN_SETS:
            print(f"{db} is training data in this run (CSC689_TRAIN) – not used as a test set", flush=True)
            continue
        if not (C.CACHE_DIR / f"{db}.npz").exists():
            print(f"!! cache/{db}.npz missing (download failed?) – {db} skipped", flush=True)
            continue
        ext = data.load(db)
        loader = T.make_loader(ext["X"], ext["R"], ext["y"], scaler, batch=1024)
        out_dir = C.RESULTS_DIR / f"external_{db}" / ("" if a.budget == 32 else "8k")
        out_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for seed in a.seeds:
            for name, model in build_models(seed, ds1, scaler, dev, a.budget).items():
                m = T.evaluate(model, loader, dev)
                np.savez_compressed(out_dir / f"{name}_s{seed}.npz", probs=m["_probs"].astype(np.float32),
                                    pred=m["_pred"].astype(np.int8), y=m["_y"].astype(np.int8),
                                    rec=ext["rec"], sample=ext["sample"])
                rows.append({"model": name, "seed": seed, **{k: v for k, v in m.items() if not k.startswith("_") and k != "cm"}})
                print(f"{db} {name:14s} s{seed} acc {m['acc']:.3f} Se_S {m['Se_S']:.3f} PPV_S {m['PPV_S']:.3f} Se_V {m['Se_V']:.3f} F1_S {m['F1_S']:.3f}", flush=True)
        df = pd.DataFrame(rows); df.to_csv(out_dir / "summary.csv", index=False)
        ext_rank = df.groupby("model")["F1_S"].mean()
        common = ds2_rank.index.intersection(ext_rank.index)
        rho = sps.spearmanr(ds2_rank[common], ext_rank[common])
        print(f"\n{db}: Spearman rho (model ranking by F1_S, DS2 vs {db}) = {rho.statistic:.3f}  p = {rho.pvalue:.3f}")
        print(pd.DataFrame({"DS2_F1_S": ds2_rank[common], f"{db}_F1_S": ext_rank[common]}).round(3).to_string())
        # record-level hours for FA/h in stats.py
        np.save(out_dir / "rec_hours.npy", np.stack([ext["rec_ids"], ext["rec_hours"]]))


if __name__ == "__main__":
    main()
