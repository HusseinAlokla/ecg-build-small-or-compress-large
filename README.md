# Build small or compress large? Tiny ECG classifiers on unseen patients

Code, results and figure data for the paper:

> **Build small or compress large? A patient-adaptive tiny classifier and a rare-beat audit of compressed ECG models on unseen patients**
> Hussein Alokla, Hasan Ramadan, Mohammad Watfa. Computer Science Department, Lebanese American University (LAU).

The study asks whether, at equal int8 memory (32 kB and 8 kB), it is better to **compress a large ECG classifier** (post-training quantization, quantization-aware training, structured pruning, knowledge distillation) or to **build a tiny model from scratch**. Every model is evaluated per AAMI class (N, S, V, F) and per patient on unseen patients (MIT-BIH inter-patient DS1 → DS2), on two external databases without retraining (SVDB, INCART), and at the alarm level (AF episodes, VT runs, S burden).

## Main results (MIT-BIH DS2, 32 kB, mean of 5 seeds)

| Model | Size (int8) | Accuracy | S Se / PPV | V F1 | F Se / PPV |
|---|---|---|---|---|---|
| Reference FP32 | 61.8 kB | 89.2 | 25.4 / 30.1 | 71.0 | 33.7 / 21.3 |
| PTQ int8 | 61.8 kB | 90.8 | 23.7 / 30.9 | 78.2 | 35.2 / 20.3 |
| Pruned int8 | 32.1 kB | 91.3 | 24.8 / 30.7 | 81.0 | 32.9 / 19.9 |
| Distilled int8 | 31.9 kB | 93.1 | 25.0 / 34.4 | 89.8 | 43.8 / 24.2 |
| **Proposed int8** | 31.9 kB | **93.6** | 23.0 / 31.1 | **90.6** | **47.6 / 46.1** |

- On SVDB, quantization and pruning lowered S sensitivity by up to 3.6 points while accuracy rose (hidden loss significant for 4 of 6 compressed variants).
- On INCART, the proposed model's S F1 exceeded pruning by 4.9 points and QAT by 4.6 points (95% CIs exclude zero).
- False VT alarms: 9.7 per hour (reference) vs 1.0 per hour (proposed int8).

See the paper for all results, confidence intervals and limitations.

## Requirements

- Python 3.10+, PyTorch 2.4+ (a CUDA GPU is strongly recommended; experiments ran on one NVIDIA RTX 3060)
- `pip install -r requirements.txt`
- MATLAB R2020a+ (only to redraw the figures)

## Data

The ECG data are **not** included. The scripts download them from [PhysioNet](https://physionet.org/) into `data/` on the first run:

- MIT-BIH Arrhythmia Database (`mitdb`, ~100 MB)
- MIT-BIH Supraventricular Arrhythmia Database (`svdb`) and St. Petersburg INCART database (`incartdb`, ~200 MB together)

## How to run

```bash
pip install -r requirements.txt
python run_all.py          # main experiment (v4), about 3–4 hours on one GPU
python run_all.py --list   # show the steps and their expected run time
python run_v5.py           # optional extension: training on DS1 + SVDB, about 5–7 hours
```

`run_all.py` runs every step in its own process, logs to `results_v4/run_all.log`, stops at the first error, and skips finished steps when run again (`--from <step>` restarts from one step). All numerical settings of the method are in `config.py`.

## Repository structure

| Path | Contents |
|---|---|
| `config.py` | every setting of the methodology (split, window, features, budgets, training, statistics) |
| `data.py`, `features.py`, `check_data.py` | PhysioNet download, beat extraction, own-template input and the 16 rhythm-context features |
| `models.py` | shared skeleton, reference CNN and tiny depthwise-separable CNN |
| `quant.py`, `prune.py`, `train.py`, `tune.py` | int8 quantization (PTQ/QAT), structured pruning, training and distillation, learning-rate selection by patient-grouped CV on DS1 |
| `run_core.py`, `external.py` | main DS2 experiment (32 kB and 8 kB) and external validation on SVDB and INCART |
| `stats.py` | hidden loss, hierarchical bootstrap CIs, Wilcoxon + Holm, Friedman, Spearman ρ |
| `alarms.py` | AF, VT and S-burden alarm layer |
| `run_ablation.py`, `robust.py`, `baselines.py`, `explain.py` | ablation, robustness checks, classical ML baselines, SHAP (expected gradients) |
| `run_all.py`, `run_v5.py` | one-command pipelines for the main experiment and the extension |
| `results_v4/`, `results_v4_causal/`, `results_v5/`, `results/` | per-seed predictions, summaries, per-patient tables and statistics (v4 main, causal check, v5 extension, first design v3) |
| `checkpoints_v4/`, `checkpoints_v5/` | trained model weights for every model and seed |
| `matlab/` | `make_figures.m` and the exported data files used to draw Figs. 2–11 of the paper |

## Figures

Open MATLAB in `matlab/` and run `make_figures`; the figures are written to `matlab/figures/` (PNG at 600 dpi and PDF). See `matlab/README.txt` for which function and data file make each figure.

## Citation

If you use this code, please cite the paper (citation details will be added after publication).
