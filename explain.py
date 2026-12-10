"""SHAP explanations (expected gradients) for the proposed tiny model (FP32 weights of the
deployed int8 model; 5 seeds), MIT-BIH DS2. Analysis only – nothing here changes a model.

Expected gradients (Erion et al. 2021) = SHAP values for differentiable models: for a beat x,
    phi_i = E_{b ~ background, a ~ U(0,1)} [ (x_i - b_i) * d f(b + a (x - b)) / d x_i ]
with the background = 200 random DS1 (training) beats. f = the logit of the class explained.
Inputs explained: the 16 context features (standardised) and the beat-minus-template
channel (252 samples, summarised by region: P wave, QRS, ST-T).

Outputs (results_v4/explain/):
  shap_context_<class>.csv     mean |SHAP| and mean signed SHAP per context feature, per seed
  shap_S_groups.csv            signed SHAP on true S beats: detected vs missed, patient 232,
                               patient 222, other patients
  fig_shap_context.png, fig_shap_S_missed.png

    python explain.py
"""
import numpy as np
import pandas as pd
import torch

import config as C
import data
import models as M
import train as T

N_BG, N_ALPHA, MAX_BEATS = 200, 16, 600
REGIONS = {"P wave (-250..-80 ms)": slice(0, 60), "QRS (-40..+55 ms)": slice(75, 110),
           "ST-T (+55..+450 ms)": slice(110, 252)}


def expected_gradients(model, x, r, bx, br, cls, rng):
    """SHAP for one class logit; x [n,1,L], r [n,k]; returns (phi_x [n,1,L], phi_r [n,k])."""
    n = x.shape[0]
    phx = torch.zeros_like(x); phr = torch.zeros_like(r)
    for _ in range(N_ALPHA):
        j = torch.as_tensor(rng.integers(0, bx.shape[0], n))
        b_x, b_r = bx[j], br[j]
        a = torch.rand(n, 1, 1)
        xi = (b_x + a * (x - b_x)).requires_grad_(True)
        ri = (b_r + a[:, :, 0] * (r - b_r)).requires_grad_(True)
        out = model(xi, ri)[:, cls].sum()
        gx, gr = torch.autograd.grad(out, [xi, ri])
        phx += (x - b_x) * gx
        phr += (r - b_r) * gr
    return phx / N_ALPHA, phr / N_ALPHA


def main():
    torch.set_num_threads(2)
    out = C.RESULTS_DIR / "explain"
    out.mkdir(parents=True, exist_ok=True)
    ds1, ds2 = data.load_train(), data.load("ds2")
    sc = T.RRScaler(ds1["R"])
    rng = np.random.default_rng(0)
    bg = rng.choice(len(ds1["y"]), N_BG, replace=False)
    bx = torch.tensor(ds1["X"][bg]); br = torch.tensor(sc(ds1["R"][bg]))
    names = C.CTX_FEATURES
    y, rec = ds2["y"], ds2["rec"]
    rows, srows = [], []
    for seed in C.SEEDS:
        model = M.make("tiny32")
        model.load_state_dict(torch.load(C.CKPT_DIR / f"proposed32_s{seed}.pt", map_location="cpu"))
        model.eval()
        with torch.no_grad():
            pred = model(torch.tensor(ds2["X"]), torch.tensor(sc(ds2["R"]))).argmax(1).numpy()
        for cname in ("S", "V", "F"):
            c = C.CLASS_INDEX[cname]
            idx = np.where(y == c)[0]
            if len(idx) > MAX_BEATS:
                idx = np.sort(rng.choice(idx, MAX_BEATS, replace=False))
            px, pr = expected_gradients(model, torch.tensor(ds2["X"][idx]), torch.tensor(sc(ds2["R"][idx])),
                                        bx, br, c, rng)
            pr = pr.detach().numpy(); px = px.detach().numpy()[:, 0]
            for i, f in enumerate(names):
                rows.append(dict(seed=seed, cls=cname, feature=f, mean_abs=np.abs(pr[:, i]).mean(), mean=pr[:, i].mean()))
            for rname, sl in REGIONS.items():
                v = px[:, sl].sum(1)
                rows.append(dict(seed=seed, cls=cname, feature=f"template: {rname}", mean_abs=np.abs(v).mean(), mean=v.mean()))
        # S beats in detail: why are S beats missed?
        c = 1
        groups = {"S detected": (y == 1) & (pred == 1), "S missed": (y == 1) & (pred != 1),
                  "S, patient 232": (y == 1) & (rec == 232), "S, patient 222": (y == 1) & (rec == 222),
                  "S, other patients": (y == 1) & ~np.isin(rec, [232, 222])}
        for g, mask in groups.items():
            idx = np.where(mask)[0]
            if len(idx) == 0:
                continue
            if len(idx) > MAX_BEATS:
                idx = np.sort(rng.choice(idx, MAX_BEATS, replace=False))
            px, pr = expected_gradients(model, torch.tensor(ds2["X"][idx]), torch.tensor(sc(ds2["R"][idx])),
                                        bx, br, c, rng)
            pr = pr.detach().numpy(); px = px.detach().numpy()[:, 0]
            for i, f in enumerate(names):
                srows.append(dict(seed=seed, group=g, n=len(idx), feature=f, mean=pr[:, i].mean()))
            for rname, sl in REGIONS.items():
                srows.append(dict(seed=seed, group=g, n=len(idx), feature=f"template: {rname}", mean=px[:, sl].sum(1).mean()))
        print(f"seed {seed} done", flush=True)

    df = pd.DataFrame(rows)
    for cname in ("S", "V", "F"):
        t = df[df.cls == cname].groupby("feature")[["mean_abs", "mean"]].mean().sort_values("mean_abs", ascending=False)
        t.to_csv(out / f"shap_context_{cname}.csv")
    sg = pd.DataFrame(srows).groupby(["feature", "group"])["mean"].mean().unstack("group")
    sg.to_csv(out / "shap_S_groups.csv")
    figures(df, sg, out)
    with pd.option_context("display.width", 200):
        print(df[df.cls == "S"].groupby("feature")[["mean_abs", "mean"]].mean()
              .sort_values("mean_abs", ascending=False).round(3).to_string())
        print(sg.round(3).to_string())


def figures(df, sg, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), sharey=False)
    for ax, cname in zip(axes, ("S", "V", "F")):
        t = df[df.cls == cname].groupby("feature")["mean_abs"].mean().sort_values().tail(10)
        ax.barh(t.index, t.values, color="#3b6ea5")
        ax.set_title(f"{cname} beats: what the model looks at")
        ax.set_xlabel("mean |SHAP| (logit)")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_shap_context.png", dpi=160); plt.close(fig)

    cols = [c for c in ["S detected", "S missed", "S, patient 232", "S, patient 222", "S, other patients"] if c in sg]
    top = sg[cols].abs().max(1).sort_values().tail(10).index
    t = sg.loc[top, cols]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    yy = np.arange(len(t)); h = 0.8 / len(cols)
    for k, c in enumerate(cols):
        ax.barh(yy + k * h, t[c].values, height=h, label=c)
    ax.set_yticks(yy + 0.4 - h / 2); ax.set_yticklabels(t.index, fontsize=8)
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel("mean SHAP towards 'S' (positive = pushes the beat towards S)")
    ax.set_title("Why S beats are detected or missed (proposed model, MIT-BIH test patients)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fig_shap_S_missed.png", dpi=160); plt.close(fig)


if __name__ == "__main__":
    main()
