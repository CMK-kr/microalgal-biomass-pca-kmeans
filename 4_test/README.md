# Stage 4 — Train & evaluate

Trains each variant over the six matched seeds and evaluates on the common
held-out test set, in original units (g/L).

```
reproduce.py    load tensors -> train 6 seeds -> evaluate R2/RMSE/MAE
```
`reproduce.py` imports `model.py` and `config.py` from `../3_model` and reads the
tensors from `../PC3_CL6` by default.

## Run
```
python reproduce.py                          # all three variants, ../PC3_CL6
python reproduce.py --variants x0x1          # proposed only
python reproduce.py --data-dir <DATA> --seeds 48 123 7 314 99 202 --epochs 70
```
Identical conditions per variant: six seeds (48, 123, 7, 314, 99, 202), 70 epochs,
batch 32, MAE loss, Adam (lr = 5.15e-4). The spiral image `X1` (uint8 0–255) is
divided by 255 to [0,1] before the model; `X0` is fed as-is. No post-prediction
correction is applied. Results are written to `reproduce_results.csv`.

## Expected

`reproduce.py` trains on the single bundled representation (`../PC3_CL6`), i.e. the
manuscript's *fixed-representation* setting. The retrained proposed model reaches
R² ≈ 0.790 (SD ≈ 0.005, best ≈ 0.80) — the fixed-representation value reported in
the paper; the image-only `x1` ≈ 0.572 and the sequence-only `x0` ≈ 0.78. DirectML
training is non-deterministic (±~0.01 R²).

The headline six-seed means (proposed R² = 0.781 ± 0.015, x0 0.777 ± 0.008, x1
0.572 ± 0.022) regenerate the representation per seed and are recomputed exactly —
without training — from the released per-seed predictions in
`../supplementary_experiments/paired_preds/` (see `../predictions/verify_tables.py`).

RMSE follows RMSE² = (1 − R²)·Var(y), Var(y) = 0.01304 (common test vector). The
held-out test split is never used for model or configuration selection.
