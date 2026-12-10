"""CSC689 – shared configuration for every script.

All numbers that the methodology section states live here, so the paper and the
code cannot drift apart.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"          # raw PhysioNet records
CACHE_DIR = ROOT / "cache"        # beat files (.npz)
# v3 results (14 Nov) stay untouched in results/ and checkpoints/; every v4 run
# writes to results_<RUN>/ and checkpoints_<RUN>/ (RUN from env CSC689_RUN, default "v4").
import os as _os
RUN = _os.environ.get("CSC689_RUN", "v4")
RESULTS_DIR = ROOT / f"results_{RUN}"    # per-run predictions, summaries
CKPT_DIR = ROOT / f"checkpoints_{RUN}"   # trained models

# ----------------------------------------------------------------------------
# MIT-BIH inter-patient split (de Chazal et al., 2004). Paced records
# (102, 104, 107, 217) are excluded, as AAMI recommends.
# ----------------------------------------------------------------------------
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

# AAMI EC57 classes. Q (unclassifiable, paced, fusion of paced) is dropped.
CLASSES = ["N", "S", "V", "F"]
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}
SYMBOL_TO_CLASS = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
}

# ----------------------------------------------------------------------------
# Signal processing
# ----------------------------------------------------------------------------
FS = 360                     # Hz, MIT-BIH sampling rate (external DBs are resampled to this)
LEAD = "MLII"
BAND = (0.5, 40.0)           # Hz, zero-phase Butterworth band-pass
FILTER_ORDER = 4
WIN_BEFORE = 90              # samples before the R-peak  (0.25 s)
WIN_AFTER = 162              # samples after the R-peak   (0.45 s)
WIN_LEN = WIN_BEFORE + WIN_AFTER   # 252 samples = 0.7 s
RR_LOCAL_N = 10              # beats in the local RR average
RR_LONG_N = 200              # beats in the long (causal, ~3 min) RR baseline
RR_CLIP = (0.2, 3.0)         # s; RR intervals outside this come from recording gaps

# RR features (6): prev, next, prev/local, next/local, prev/next, prev/long.
# Features 1–3 are the original specification; 4–6 were added on 11 Nov 2026
# after the pilot showed the CNN under-used the three raw RR values and that the
# 10-beat local mean hides runs of S beats (record 232): prev/long compares the
# beat with the mean of the previous 200 RR intervals (causal, about 3 minutes).
RR_FEATURES = ["rr_prev", "rr_next", "rr_prev_local", "rr_next_local", "rr_prev_next", "rr_prev_long"]

# ----------------------------------------------------------------------------
# v4 patient-adaptive inputs (27 Nov 2026), chosen by grouped CV on DS1 only.
#   med   robust (median) rhythm baselines: prev/median(10), next/median(10),
#         prev/median(50), prev - median(50)   [runs of S beats cannot pull a median]
#   irr   rhythm irregularity of the 16 RR intervals BEFORE the beat (RMSSD/median,
#         share of successive differences > 50 ms, coefficient of variation)
#         [AF is irregular everywhere; an isolated S beat sits in a regular rhythm]
#   tmpl  own-template morphology: input channel = beat minus the median of the
#         previous 8 non-premature beats of the same patient, plus 3 energy summaries of it
#         (whole window, P-wave region, QRS region)  [label-free, causal, adapts
#         to each new patient]
# FEATS selects the groups; every model in a run gets the same inputs. Set the
# environment variable CSC689_FEATS (e.g. "rr6" = the v3 inputs) for ablations.
# ----------------------------------------------------------------------------
# v5 (28 Nov 2026): optional extra TRAINING data. "ds1" = the standard protocol (v4);
# "ds1+svdb" adds the MIT-BIH Supraventricular database (78 patients, 12,194 S beats)
# to the training patients. A database used for training is never used as a test set.
TRAIN_SETS = _os.environ.get("CSC689_TRAIN", "ds1").split("+")

FEATS = _os.environ.get("CSC689_FEATS", "rr6+med+irr+tmpl+dif_only").split("+")
MED_FEATURES = ["rr_prev_med10", "rr_next_med10", "rr_prev_med50", "rr_prev_minus_med50"]
IRR_FEATURES = ["irr_rmssd16", "irr_pnn16", "irr_cv16"]
TMPL_FEATURES = ["tmpl_e_all", "tmpl_e_p", "tmpl_e_qrs"]
TEMPLATE_K = 8
TEMPLATE_GATE = 0.85     # a beat enters the template only if prev RR / median(previous 50 RR) >= 0.85
CTX_FEATURES = (RR_FEATURES
                + (MED_FEATURES if "med" in FEATS else [])
                + (IRR_FEATURES if "irr" in FEATS else [])
                + (TMPL_FEATURES if "tmpl" in FEATS else []))
# "causal" (robustness check): drop every feature that needs the NEXT beat
NEXT_FEATURES = ["rr_next", "rr_next_local", "rr_prev_next", "rr_next_med10"]
if "causal" in FEATS:
    CTX_FEATURES = [f for f in CTX_FEATURES if f not in NEXT_FEATURES]
N_RR = len(CTX_FEATURES)            # length of the context vector fed to the RR branch
IN_CH = 2 if "tmpl" in FEATS else 1  # beat (+ beat minus own template)
if "dif_only" in FEATS:              # only the patient-normalised channel (beat minus own template)
    IN_CH = 1
FEAT_DROPOUT = 0.5                   # dropout on the pooled morphology features (training only)

# ----------------------------------------------------------------------------
# Training recipe (identical for every trained model)
# ----------------------------------------------------------------------------
EPOCHS = 30
BATCH_SIZE = 256
LR = 1e-3                    # default; tune.py picks from LR_GRID per model family
LR_GRID = [3e-4, 1e-3, 3e-3]
WEIGHT_DECAY = 1e-4
SEEDS = [0, 1, 2, 3, 4]
CV_FOLDS = 5
QAT_EPOCHS = 5
QAT_LR = 1e-4
FINETUNE_EPOCHS = 10         # after pruning
FINETUNE_LR = 3e-4
CALIB_BEATS = 1000           # PTQ calibration set, drawn from training beats
if _os.environ.get("CSC689_FAST"):   # pipeline testing only: 1 epoch everywhere
    EPOCHS = QAT_EPOCHS = FINETUNE_EPOCHS = 1
KD_TEMPERATURE = 4.0
KD_LAMBDA = 0.5
AUG_SCALE = 0.10             # amplitude scale in [0.9, 1.1]
AUG_SHIFT = 5                # samples
AUG_NOISE = 0.02             # std of Gaussian noise (z-scored units)
SELECTION_CLASSES = ["S", "V"]   # macro-F1 over these picks epochs / learning rate (F is descriptive)

# ----------------------------------------------------------------------------
# Memory budgets (int8 bytes = number of parameters after BN folding)
# ----------------------------------------------------------------------------
BUDGET_MAIN = 32_000         # bytes, ~32 kB
BUDGET_SMALL = 8_000         # bytes, ~8 kB
BUDGET_TOL = 0.10            # ±10 %
MIN_BEATS_PER_PATIENT = 10   # per-patient sensitivity only when a patient has >= this many beats of the class

# ----------------------------------------------------------------------------
# External databases (no retraining)
# ----------------------------------------------------------------------------
EXTERNAL = {
    "svdb": {"db": "svdb", "fs": 128, "lead_pref": ["ECG1", "ECG"], "n_records": 78},
    "incartdb": {"db": "incartdb", "fs": 257, "lead_pref": ["II", "I"], "n_records": 75},
}

for _d in (DATA_DIR, CACHE_DIR, RESULTS_DIR, CKPT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
