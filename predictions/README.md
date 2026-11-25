# Released per-model predictions

Per-sample predictions on the common 348-sample held-out test set, one
representative run per model. Each file has columns `sampleID, y_true, y_pred,
abs_error`; every model is evaluated on the identical samples and targets.

```
pred_RandomForest.csv  pred_GradientBoosting.csv  pred_SVR_rbf.csv
pred_KNN.csv           pred_MLP.csv               pred_Ridge.csv          (ML baselines)
pred_cnn1d.csv         pred_tcn.csv               pred_cnnattn.csv
pred_transformer.csv                                                      (sequence DL baselines)
pred_proposed.csv                                                         (proposed dual-branch)
pred_x0.csv            pred_x1.csv                                        (ablations: representative seq / spiral image)
verify_tables.py                                                          (recomputes Table 2 + Table 3)
```

## Verify

```
python verify_tables.py
```

prints R2 / RMSE / MAE recomputed from each file next to the manuscript's
six-seed mean ± SD. Each value is a **single representative run** per model, so it
scatters around the six-seed mean by the DirectML training noise (a run can land
somewhat above or below the mean — e.g. the representative representative-sequence
run is on the high side, the MLP run on the low side). The manuscript therefore
reports a six-seed mean ± SD.

All models share the same target vector, so `RMSE^2 / (1 - R2)` equals the
test-target variance for every file (consistency check; `verify_tables.py` prints
this). `pred_Ridge.csv` is the configuration-selection diagnostic referenced in
Text S4, not a Table 2 row.

Six-seed per-sample predictions for the proposed model and the two ablations are
in `../supplementary_experiments/paired_preds/`.
