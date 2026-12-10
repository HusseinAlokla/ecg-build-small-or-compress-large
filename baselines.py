"""Classic machine-learning baselines on the SAME protocol (train DS1 -> test DS2, SVDB, INCART).

Answers the reviewer question "do you need deep learning at all?". Every baseline gets
the same hand-crafted inputs, built from the same cached beats:

    16 context features (6 RR + 4 median baselines + 3 irregularity + 3 template energies)
  + 21 samples of the raw beat        (every 12th sample of the 252-sample window)
  + 21 samples of beat minus template (same positions)
  = 58 features

Models
  lda      linear discriminant analysis with equal class priors (de Chazal et al. 2004 style)
  logreg   multinomial logistic regression, class-balanced
  rf       random forest, 100 trees, class-balanced
  gbm      histogram gradient boosting, sample weights 1/sqrt(class frequency) (= the CNN loss weights)

Hyper-parameters of rf and gbm: small grid chosen by the SAME patient-grouped 5-fold CV inside
DS1 and the same selection metric (macro-F1 over S and V) as tune.py. Test sets are used once.
Model size is reported as the bytes a deployed version would need (int8 for linear models,
4-byte threshold + 2-byte feature index + 1-byte child/leaf code per tree node for trees).

    python baselines.py            -> results_v4/baselines/
"""
import json
import time
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config as C
import data
import train as T

SEEDS = C.SEEDS
TESTS = ["ds2", "svdb", "incartdb"]
GRIDS = {
    "rf": [dict(max_depth=d, min_samples_leaf=l) for d in (10, 16) for l in (5, 20)],
    "gbm": [dict(max_leaf_nodes=n, learning_rate=lr) for n in (15, 31) for lr in (0.05, 0.1)],
}


def features(d_raw):
    """58 hand-crafted features from a raw cache dict."""
    import features as FE
    n_med = len(C.MED_FEATURES)
    ctx = np.concatenate([d_raw["R"], d_raw["E"][:, :n_med], d_raw["E"][:, n_med:],
                          FE.template_scalars(d_raw["X"], d_raw["D"])], axis=1)
    pos = np.arange(0, C.WIN_LEN, 12)
    return np.concatenate([ctx, d_raw["X"][:, pos], d_raw["D"][:, pos]], axis=1).astype(np.float32)


def make(name, seed, hp=None):
    hp = hp or {}
    if name == "lda":
        return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(priors=[0.25] * 4))
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))
    if name == "rf":
        return RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=seed, **hp)
    if name == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, random_state=seed, **hp)
    raise ValueError(name)


def fit(model, name, X, y):
    if name == "gbm":
        w = T.class_weights(y).numpy()[y]
        model.fit(X, y, sample_weight=w)
    else:
        model.fit(X, y)
    return model


def size_bytes(model, name):
    if name in ("lda", "logreg"):
        est = model[-1]
        return int(est.coef_.size + est.intercept_.size * 4)          # int8 weights + int32 biases
    if name == "rf":
        return int(sum(t.tree_.node_count for t in model.estimators_) * 7)
    if name == "gbm":
        return int(sum(p.nodes.shape[0] for preds in model._predictors for p in preds) * 7)


def select(name, X, y, rec):
    """Grid search by grouped CV on DS1 (seed 0), selection = macro-F1(S, V)."""
    if name not in GRIDS:
        return {}, None
    folds = T.grouped_folds(y, rec, seed=0)
    best, scores = None, []
    for hp in GRIDS[name]:
        pred = np.zeros_like(y)
        for tr, va in folds:
            pred[va] = fit(make(name, 0, hp), name, X[tr], y[tr]).predict(X[va])
        m = T.metrics(y, pred)
        scores.append((hp, m["selection"]))
        if best is None or m["selection"] > best[1]:
            best = (hp, m["selection"])
    return best[0], scores


def main():
    out = C.RESULTS_DIR / "baselines"
    out.mkdir(parents=True, exist_ok=True)
    raw = {s: data.load(s, raw=True) for s in ["ds1"] + TESTS}
    feats = {s: features(d) for s, d in raw.items()}
    X1, y1, r1 = feats["ds1"], raw["ds1"]["y"].astype(int), raw["ds1"]["rec"]
    rows, chosen = [], {}
    for name in ["lda", "logreg", "rf", "gbm"]:
        t = time.time()
        hp, scores = select(name, X1, y1, r1)
        chosen[name] = dict(hp=hp, cv=[(str(h), round(s, 4)) for h, s in (scores or [])])
        seeds = SEEDS if name in ("rf", "gbm") else [0]
        for seed in seeds:
            model = fit(make(name, seed, hp), name, X1, y1)
            sz = size_bytes(model, name)
            for ts in TESTS:
                y = raw[ts]["y"].astype(int)
                pred = model.predict(feats[ts])
                m = T.metrics(y, pred)
                rows.append({"model": f"ml_{name}", "test": ts, "seed": seed, "size_bytes": sz,
                             **{k: v for k, v in m.items() if not k.startswith("_") and k != "cm"}})
                np.savez_compressed(out / f"ml_{name}_{ts}_s{seed}.npz", pred=pred.astype(np.int8),
                                    y=y.astype(np.int8), rec=raw[ts]["rec"])
        print(f"{name}: hp {hp}  {time.time() - t:.0f} s", flush=True)
        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    (out / "chosen_hp.json").write_text(json.dumps(chosen, indent=1))
    df = pd.DataFrame(rows)
    cols = ["acc", "Se_S", "PPV_S", "F1_S", "Se_V", "PPV_V", "F1_V", "Se_F", "PPV_F", "size_bytes"]
    agg = df.groupby(["test", "model"])[cols].mean()
    agg.to_csv(out / "table_main.csv")
    with pd.option_context("display.width", 250):
        print(agg.round(3).to_string())


if __name__ == "__main__":
    main()
