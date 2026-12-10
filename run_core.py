"""Phase 1 – core experiment: every model, every seed, trained on DS1, tested on DS2.

    python run_core.py --quick             # 1-minute smoke test
    python run_core.py                     # 5 seeds, ~32 kB budget
    python run_core.py --budget 8          # the ~8 kB arm
    python run_core.py --int4              # adds simulated int4 PTQ/QAT of the reference

Models per seed (int8 = PTQ with 1,000 calibration beats from DS1):
    ref_fp32        reference CNN, full precision
    ref_ptq8        + post-training int8
    ref_qat8        + quantization-aware fine-tuning, int8
    pruned_fp32     reference pruned by channel L2 norm to the budget, fine-tuned
    pruned_int8     + int8
    distill_fp32    tiny DS-CNN trained with knowledge distillation from ref_fp32
    distill_int8    + int8
    proposed_fp32   tiny DS-CNN trained from scratch (same recipe, no teacher)
    proposed_int8   + int8

Outputs in results/core/: <model>_s<seed>.npz (probs, pred, y, rec, sample),
summary.csv (one row per model × seed), sizes.json, logs/.
"""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch

import config as C
import data
import models as M
import quant as Q
import prune as P
import train as T

RESULT_SUB = "core"


def lr_for(kind: str) -> float:
    """Learning rate per model family; tune.py writes results/lr.json, else the default."""
    p = C.RESULTS_DIR / "lr.json"
    if p.exists():
        d = json.loads(p.read_text())
        return float(d.get(kind, C.LR))
    return C.LR


class Logger:
    def __init__(self, path: Path):
        self.f = open(path, "a")

    def __call__(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n"); self.f.flush()


def save_run(out_dir: Path, name: str, seed: int, m: dict, ds2: dict, extra: dict, rows: list, log):
    np.savez_compressed(out_dir / f"{name}_s{seed}.npz", probs=m["_probs"].astype(np.float32),
                        pred=m["_pred"].astype(np.int8), y=m["_y"].astype(np.int8),
                        rec=ds2["rec"], sample=ds2["sample"])
    row = {"model": name, "seed": seed, **{k: v for k, v in m.items() if not k.startswith("_") and k != "cm"}, **extra}
    rows.append(row)
    log(f"  {name:14s} s{seed}  acc {m['acc']:.4f}  Se_S {m['Se_S']:.3f} PPV_S {m['PPV_S']:.3f}  "
        f"Se_V {m['Se_V']:.3f} PPV_V {m['PPV_V']:.3f}  Se_F {m['Se_F']:.3f}  F1_S {m['F1_S']:.3f}")


def quant_eval(model, bits, calib_loader, test_loader, dev):
    qm = Q.quantize(model, bits)
    Q.calibrate(qm, calib_loader, dev)
    return qm, T.evaluate(qm, test_loader, dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    ap.add_argument("--budget", type=int, default=32, choices=[32, 8])
    ap.add_argument("--int4", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--save-quick", action="store_true", help="(testing) save checkpoints in --quick mode too")
    a = ap.parse_args()

    dev = T.device()
    out_dir = C.RESULTS_DIR / (RESULT_SUB if a.budget == 32 else f"{RESULT_SUB}_8k")
    (out_dir / "logs").mkdir(parents=True, exist_ok=True)
    log = Logger(out_dir / "logs" / f"run_{time.strftime('%Y%m%d_%H%M%S')}.log")
    log(f"Device: {dev}  torch {torch.__version__}  budget {a.budget} kB  seeds {a.seeds}")

    ds1, ds2 = data.load_train(), data.load("ds2")
    epochs = a.epochs or C.EPOCHS
    ft_epochs, qat_epochs = C.FINETUNE_EPOCHS, C.QAT_EPOCHS
    if a.quick:
        rng = np.random.default_rng(0)
        ds1 = T.subset(ds1, np.sort(rng.choice(len(ds1["y"]), 4000, replace=False)))
        ds2 = T.subset(ds2, np.sort(rng.choice(len(ds2["y"]), 4000, replace=False)))
        epochs, ft_epochs, qat_epochs = 1, 1, 1
        a.seeds = a.seeds[:1]
    budget = C.BUDGET_MAIN if a.budget == 32 else C.BUDGET_SMALL
    tiny_kind = "tiny32" if a.budget == 32 else "tiny8"

    scaler = T.RRScaler(ds1["R"])                # training statistics only
    weights = T.class_weights(ds1["y"])
    test_loader = T.make_loader(ds2["X"], ds2["R"], ds2["y"], scaler, batch=1024)
    sizes = {}
    rows = []
    summary_path = out_dir / "summary.csv"

    for seed in a.seeds:
        log(f"=== seed {seed} ===")
        T.seed_all(seed)
        train_loader = T.make_loader(ds1["X"], ds1["R"], ds1["y"], scaler, shuffle=True, augment=True, seed=seed)
        calib_idx = np.random.default_rng(seed).choice(len(ds1["y"]), min(C.CALIB_BEATS, len(ds1["y"])), replace=False)
        calib_loader = T.make_loader(ds1["X"][calib_idx], ds1["R"][calib_idx], ds1["y"][calib_idx], scaler, batch=256)

        # ---------------- reference FP32 ----------------
        ckpt = C.CKPT_DIR / f"ref_s{seed}.pt"
        ref = M.make("ref")
        loaded = False
        if ckpt.exists() and not a.quick:
            try:
                ref.load_state_dict(torch.load(ckpt, map_location="cpu")); log("loaded " + ckpt.name); loaded = True
            except RuntimeError:
                log(f"{ckpt.name} does not match the current architecture/features -> retraining")
        if not loaded:
            t0 = time.time()
            ref, _ = T.train(ref, train_loader, epochs=epochs, lr=lr_for("ref"), weights=weights, dev=dev, log=log, tag="ref")
            log(f"ref trained in {(time.time()-t0)/60:.1f} min")
            if not a.quick or a.save_quick:
                torch.save(ref.state_dict(), ckpt)
        sizes["ref_fp32"] = M.summary(ref, "ref_fp32")
        if a.budget == 32:
            save_run(out_dir, "ref_fp32", seed, T.evaluate(ref, test_loader, dev), ds2, {"bits": 32}, rows, log)
            # PTQ int8
            qm, m = quant_eval(ref, 8, calib_loader, test_loader, dev)
            save_run(out_dir, "ref_ptq8", seed, m, ds2, {"bits": 8}, rows, log)
            # QAT int8
            qm, _ = T.train(qm, train_loader, epochs=qat_epochs, lr=C.QAT_LR, weights=weights, dev=dev, log=log, tag="ref-qat8")
            save_run(out_dir, "ref_qat8", seed, T.evaluate(qm, test_loader, dev), ds2, {"bits": 8}, rows, log)
            if not a.quick or a.save_quick:
                torch.save(qm.state_dict(), C.CKPT_DIR / f"ref_qat8_s{seed}.pt")
            if a.int4:
                qm, m = quant_eval(ref, 4, calib_loader, test_loader, dev)
                save_run(out_dir, "ref_ptq4", seed, m, ds2, {"bits": 4}, rows, log)
                qm, _ = T.train(qm, train_loader, epochs=qat_epochs, lr=C.QAT_LR, weights=weights, dev=dev, log=log, tag="ref-qat4")
                save_run(out_dir, "ref_qat4", seed, T.evaluate(qm, test_loader, dev), ds2, {"bits": 4}, rows, log)

        # ---------------- route A: prune + fine-tune + int8 ----------------
        T.seed_all(seed)
        pruned = P.prune_ref(ref, budget)
        pruned, _ = T.train(pruned, train_loader, epochs=ft_epochs, lr=C.FINETUNE_LR, weights=weights, dev=dev, log=log, tag="pruned-ft")
        sizes["pruned"] = {**M.summary(pruned, "pruned"), **pruned.prune_info}
        if not a.quick or a.save_quick:
            torch.save(pruned.state_dict(), C.CKPT_DIR / f"pruned{a.budget}_s{seed}.pt")
        save_run(out_dir, "pruned_fp32", seed, T.evaluate(pruned, test_loader, dev), ds2, {"bits": 32}, rows, log)
        _, m = quant_eval(pruned, 8, calib_loader, test_loader, dev)
        save_run(out_dir, "pruned_int8", seed, m, ds2, {"bits": 8}, rows, log)

        # ---------------- route B: distil into tiny + int8 ----------------
        T.seed_all(seed)
        dist = M.make(tiny_kind)
        dist, _ = T.train(dist, train_loader, epochs=epochs, lr=lr_for("tiny"), weights=weights, teacher=ref, dev=dev, log=log, tag="distill")
        if not a.quick or a.save_quick:
            torch.save(dist.state_dict(), C.CKPT_DIR / f"distill{a.budget}_s{seed}.pt")
        sizes["tiny"] = M.summary(dist, tiny_kind)
        save_run(out_dir, "distill_fp32", seed, T.evaluate(dist, test_loader, dev), ds2, {"bits": 32}, rows, log)
        _, m = quant_eval(dist, 8, calib_loader, test_loader, dev)
        save_run(out_dir, "distill_int8", seed, m, ds2, {"bits": 8}, rows, log)

        # ---------------- route C: proposed, built small from scratch + int8 ----------------
        T.seed_all(seed)
        prop = M.make(tiny_kind)
        prop, _ = T.train(prop, train_loader, epochs=epochs, lr=lr_for("tiny"), weights=weights, dev=dev, log=log, tag="proposed")
        if not a.quick or a.save_quick:
            torch.save(prop.state_dict(), C.CKPT_DIR / f"proposed{a.budget}_s{seed}.pt")
        save_run(out_dir, "proposed_fp32", seed, T.evaluate(prop, test_loader, dev), ds2, {"bits": 32}, rows, log)
        _, m = quant_eval(prop, 8, calib_loader, test_loader, dev)
        save_run(out_dir, "proposed_int8", seed, m, ds2, {"bits": 8}, rows, log)

        # write after every seed so a crash loses nothing
        with open(summary_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        T.save_json(sizes, out_dir / "sizes.json")

    log("done. summary -> " + str(summary_path))
    print_table(rows, log)


def print_table(rows, log=print):
    import pandas as pd
    df = pd.DataFrame(rows)
    cols = ["acc", "Se_S", "PPV_S", "F1_S", "Se_V", "PPV_V", "F1_V", "Se_F", "macroF1_SV"]
    g = df.groupby("model", sort=False)[cols].agg(["mean", "std"])
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        log("\n" + g.to_string())


if __name__ == "__main__":
    main()
