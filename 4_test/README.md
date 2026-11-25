# Stage 4 — 테스트 (train & evaluate)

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

## Expected (six-seed mean; DirectML training is non-deterministic, ±~0.01 R²)

| variant | R² (mean ± SD) | best | RMSE (g/L) |
|---------|----------------|------|------------|
| x0 (representative sequence) | 0.779 ± 0.007 | 0.788 | 0.054 |
| x1 (spiral image)            | 0.549 ± 0.043 | 0.595 | 0.077 |
| **x0x1 (proposed)**          | **0.790 ± 0.012** | **0.814** | **0.052** |

RMSE follows RMSE² = (1 − R²)·Var(y), Var(y) = 0.01304 (common test vector). The
held-out test split is never used for model or configuration selection.
