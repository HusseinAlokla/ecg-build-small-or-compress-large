"""Training / evaluation utilities shared by every experiment script.

Recipe (identical for all trained models): AdamW, cosine schedule, class-balanced
cross-entropy with weights ∝ 1/sqrt(n_c) (eq. 4), mild augmentation (amplitude
scale, ±5-sample shift, Gaussian noise), RR features standardised with the
training-set mean/std, best epoch chosen by macro-F1 over S and V on the
validation patients (when a validation set is given, else last epoch).
Knowledge distillation (eq. 9) is switched on by passing a teacher.
"""
import json
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold

import config as C


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def seed_all(seed: int):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
class RRScaler:
    def __init__(self, R: np.ndarray):
        self.mean = R.mean(0).astype(np.float32)
        self.std = (R.std(0) + 1e-6).astype(np.float32)

    def __call__(self, R):
        return (R - self.mean) / self.std

    def to_dict(self):
        return dict(mean=self.mean.tolist(), std=self.std.tolist())


class BeatDataset(Dataset):
    def __init__(self, X, R, y, scaler: RRScaler, augment=False, rng_seed=0):
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.R = torch.from_numpy(scaler(R).astype(np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.augment = augment
        self.g = torch.Generator().manual_seed(rng_seed)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.X[i]
        if self.augment:
            scale = 1 + (torch.rand(1, generator=self.g).item() * 2 - 1) * C.AUG_SCALE
            shift = int(torch.randint(-C.AUG_SHIFT, C.AUG_SHIFT + 1, (1,), generator=self.g))
            x = torch.roll(x * scale, shift, dims=-1)
            x = x + torch.randn(x.shape, generator=self.g) * C.AUG_NOISE
        return x, self.R[i], self.y[i]


def make_loader(X, R, y, scaler, batch=C.BATCH_SIZE, shuffle=False, augment=False, seed=0):
    ds = BeatDataset(X, R, y, scaler, augment=augment, rng_seed=seed)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=0, drop_last=False)


def class_weights(y: np.ndarray) -> torch.Tensor:
    n = np.array([(y == i).sum() for i in range(len(C.CLASSES))], dtype=np.float64)
    w = 1 / np.sqrt(np.maximum(n, 1))
    w = w / w.mean()                      # eq. 4 normalisation
    return torch.tensor(w, dtype=torch.float32)


def grouped_folds(y, groups, n_splits=C.CV_FOLDS, seed=0):
    """Patient-grouped, class-stratified folds on DS1 (model selection / tuning)."""
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(y)), y, groups))


def subset(d: dict, idx):
    return {k: (v[idx] if k in ("X", "R", "y", "rec", "sample", "rhythm") else v) for k, v in d.items()}


# ----------------------------------------------------------------------------
# metrics (eq. 12)
# ----------------------------------------------------------------------------
def metrics(y_true, y_pred) -> dict:
    k = len(C.CLASSES)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(k)))
    tp = np.diag(cm).astype(float)
    fn = cm.sum(1) - tp
    fp = cm.sum(0) - tp
    se = tp / np.maximum(tp + fn, 1)
    ppv = tp / np.maximum(tp + fp, 1)
    f1 = 2 * se * ppv / np.maximum(se + ppv, 1e-9)
    out = {"acc": float(tp.sum() / cm.sum())}
    for i, c in enumerate(C.CLASSES):
        out[f"Se_{c}"] = float(se[i]); out[f"PPV_{c}"] = float(ppv[i]); out[f"F1_{c}"] = float(f1[i])
    out["macroF1_SVF"] = float(np.mean([f1[C.CLASS_INDEX[c]] for c in ("S", "V", "F")]))
    out["macroF1_SV"] = float(np.mean([f1[C.CLASS_INDEX[c]] for c in ("S", "V")]))
    out["selection"] = float(np.mean([f1[C.CLASS_INDEX[c]] for c in C.SELECTION_CLASSES]))
    out["cm"] = cm.tolist()
    return out


@torch.no_grad()
def predict(model, loader, dev=None):
    dev = dev or device()
    model.eval().to(dev)
    probs, ys = [], []
    for x, r, y in loader:
        logits = model(x.to(dev), r.to(dev))
        probs.append(F.softmax(logits, 1).cpu().numpy()); ys.append(y.numpy())
    probs = np.concatenate(probs); ys = np.concatenate(ys)
    return probs, probs.argmax(1), ys


def evaluate(model, loader, dev=None) -> dict:
    probs, pred, y = predict(model, loader, dev)
    m = metrics(y, pred)
    m["_probs"], m["_pred"], m["_y"] = probs, pred, y
    return m


# ----------------------------------------------------------------------------
# training loop
# ----------------------------------------------------------------------------
def kd_loss(student_logits, teacher_logits, y, weights, T=C.KD_TEMPERATURE, lam=C.KD_LAMBDA):
    ce = F.cross_entropy(student_logits, y, weight=weights)
    kl = F.kl_div(F.log_softmax(student_logits / T, 1), F.softmax(teacher_logits / T, 1),
                  reduction="batchmean") * T * T
    return lam * ce + (1 - lam) * kl


def focal_loss(logits, y, weights, gamma=2.0):
    """Eq. 5: class-weighted focal loss."""
    logp = F.log_softmax(logits, 1).gather(1, y[:, None]).squeeze(1)
    p = logp.exp()
    w = weights[y] if weights is not None else torch.ones_like(p)
    return -(w * (1 - p) ** gamma * logp).mean()


def train(model, train_loader, val_loader=None, epochs=C.EPOCHS, lr=C.LR, wd=C.WEIGHT_DECAY,
          weights=None, teacher=None, dev=None, log=print, tag="", loss_type="balanced"):
    """Returns (best_model_state, history). Model selection on `selection` metric of val_loader.
    loss_type: 'balanced' (eq. 4, default), 'plain' (unweighted CE), 'focal' (eq. 5)."""
    if loss_type == "plain":
        weights = None
    dev = dev or device()
    model.to(dev)
    if teacher is not None:
        teacher.eval().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    weights = weights.to(dev) if weights is not None else None
    best, best_state, hist = -1.0, None, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        tot, nb = 0.0, 0
        for x, r, y in train_loader:
            x, r, y = x.to(dev), r.to(dev), y.to(dev)
            logits = model(x, r)
            if teacher is None:
                loss = focal_loss(logits, y, weights) if loss_type == "focal" else F.cross_entropy(logits, y, weight=weights)
            else:
                with torch.no_grad():
                    tl = teacher(x, r)
                loss = kd_loss(logits, tl, y, weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tot += loss.item(); nb += 1
        rec = {"epoch": ep + 1, "loss": tot / max(nb, 1), "time": time.time() - t0}
        if val_loader is not None:
            m = evaluate(model, val_loader, dev)
            rec.update({k: v for k, v in m.items() if not k.startswith("_") and k != "cm"})
            if m["selection"] > best:
                best, best_state = m["selection"], {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        hist.append(rec)
        if log:
            msg = f"{tag} ep {ep+1:02d} loss {rec['loss']:.4f}"
            if val_loader is not None:
                msg += f"  val sel {rec['selection']:.3f} Se_S {rec['Se_S']:.2f} Se_V {rec['Se_V']:.2f}"
            log(msg)
    if best_state is None:
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, hist


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
