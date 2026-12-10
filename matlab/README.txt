MATLAB figures for the paper "Build small or compress large?"
==============================================================

1. Unzip this folder anywhere. Keep make_figures.m next to the folder figure_data/.
2. Open MATLAB (R2020a or newer), cd into this folder and run:    make_figures
3. The figures are written to figures/ as PNG (600 dpi) and PDF (vector).
   To redraw a single figure, run the first section of the script, then call e.g. fig05().
   (Note: the script was written without access to MATLAB, so if a line errors, it is
   usually a small fix. The data files are correct.)

Figure  -> function -> data file(s)
  Fig. 1  -> draw by hand (design overview, see caption in the paper)
  Fig. 2  -> fig02 -> fig02_beats.csv               beat, own template, difference (N, S, V, F)
  Fig. 3  -> fig03 -> fig03_ds2_classwise_v4.csv    Se/PPV per class, DS2, 32 kB
  Fig. 4  -> fig04 -> fig04_rq1_ci.csv              RQ1 forest plot (dSe_S and H_S with 95% CI)
  Fig. 5  -> fig05 -> fig05_rq2_ci.csv              RQ2 forest plot (F1_S proposed minus each model)
  Fig. 6  -> fig06 -> fig06_per_patient_S.csv       per-patient S sensitivity map
  Fig. 7  -> fig07 -> fig07_size_performance.csv    size vs macro-F1(S,V)
  Fig. 8  -> fig08 -> fig08_ablation.csv            ablation
  Fig. 9  -> fig09 -> fig09a_shap_{S,V,F}.csv, fig09b_shap_S_groups.csv   SHAP
  Fig. 10 -> fig10 -> fig10_alarms_v4.csv           AF / VT alarms
  Fig. 11 -> fig11 -> fig11_v4_v5.csv               v4 vs v5 (extra training data)

All values are fractions (0-1) in the CSV files; the script converts them to % or points.
Every number comes from the result files of the experiments (results_v4, results_v5,
results_v4/explain, results_v4/baselines). Style (colours, fonts, sizes) is up to you:
the figures are yours to adjust.
