"""Sanity checks on the beat files. Expected (MIT-BIH, 11 Nov 2026 pipeline):
    DS1: N 45,824  S 943  V 3,788  F 414   (50,969)
    DS2: N 44,218  S 1,836  V 3,219  F 388 (49,661)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
import data

ds1, ds2 = data.load("ds1"), data.load("ds2")
print("shapes  DS1:", ds1["X"].shape, ds1["R"].shape, "| DS2:", ds2["X"].shape, ds2["R"].shape)
print("\nClass counts (N, S, V, F)")
for name, d in (("DS1", ds1), ("DS2", ds2)):
    cnt = {c: int((d["y"] == i).sum()) for i, c in enumerate(C.CLASSES)}
    print(f"  {name}: {cnt}  total={len(d['y'])}")

ov = set(ds1["rec_ids"]) & set(ds2["rec_ids"])
print("\nPatient overlap DS1/DS2:", ov or "none", " (OK)" if not ov else " (BAD)")
ok = all(np.isfinite(d[k]).all() for d in (ds1, ds2) for k in ("X", "R"))
print("No NaN/inf in beats or RR features  (OK)" if ok else "NaN/inf FOUND (BAD)")

print("\nRR feature ranges on DS1 (prev, next, prev/local, next/local, prev/next, prev/long):")
for j, f in enumerate(C.RR_FEATURES):
    v = ds1["R"][:, j]
    print(f"  {f:14s} min {v.min():.3f}  median {np.median(v):.3f}  max {v.max():.3f}")

print("\nS/V/F beats per DS2 patient (per-patient tests need >=10 beats of the class)")
n_s = 0
for r in ds2["rec_ids"]:
    m = ds2["rec"] == r
    s, v, f = [(ds2["y"][m] == k).sum() for k in (1, 2, 3)]
    n_s += s >= C.MIN_BEATS_PER_PATIENT
    print(f"  {r}: S={s:4d} V={v:4d} F={f:3d}")
print(f"DS2 patients with >={C.MIN_BEATS_PER_PATIENT} S beats: {n_s}")

print(f"\nv4 inputs: FEATS={C.FEATS}  context vector {C.N_RR} features, {C.IN_CH} input channel(s)")
for j, f in enumerate(C.CTX_FEATURES[len(C.RR_FEATURES):], start=len(C.RR_FEATURES)):
    v = ds1["R"][:, j]
    print(f"  {f:20s} min {v.min():.3f}  median {np.median(v):.3f}  max {v.max():.3f}")
expected = {"ds1": (45824, 943, 3788, 414), "ds2": (44218, 1836, 3219, 388)}
for name, d in (("ds1", ds1), ("ds2", ds2)):
    got = tuple(int((d["y"] == i).sum()) for i in range(4))
    assert got == expected[name], f"{name} class counts {got} differ from the expected {expected[name]}"
assert ok, "NaN/inf in the inputs"
print("\nAll checks passed.")

rh = ds2["rhythm"]
print("\nRhythm labels in DS2 (beats):", {k: int((rh == k).sum()) for k in np.unique(rh)})

fig, ax = plt.subplots(1, 4, figsize=(14, 3))
t = (np.arange(C.WIN_LEN) - C.WIN_BEFORE) / C.FS
for i, c in enumerate(C.CLASSES):
    idx = np.where(ds1["y"] == i)[0][:30]
    ax[i].plot(t, ds1["X"][idx, 0].T, lw=0.5, alpha=0.6)
    ax[i].set_title(f"{c} (DS1, 30 beats)"); ax[i].axvline(0, color="k", lw=0.5)
plt.tight_layout(); plt.savefig("sample_beats.png", dpi=120)
print("\nSaved sample_beats.png  (look at it: R-peak should sit at t=0)")
