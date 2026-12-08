# Reproduction package — AFDW concentration estimation (Algal Research)

Full source for the manuscript's core experiment, split into four stages so each
part can be read and run on its own:

```
repro/
  1_integrated_dataset/   raw UFS files -> integrated dataset (Eq 1-2) + imputation
  2_input_dataset/        outlier removal, preprocessing, PCA-K-means (X0) + spiral image (X1)
  3_model/                dual-branch network (~4.0M params) + ablation variants
  4_test/                 train 6 seeds and evaluate R2/RMSE/MAE on the held-out test set
  predictions/            released per-model predictions on the test set + verify_tables.py (Table 2/3)
  supplementary_experiments/  external-split generalization (Table S7) + feature-group ablation (Table S6) + paired tests
  PC3_CL6/                dataset tensors (X0.npy, X1.npz, y.npy, ...) shared by all stages
  requirements.txt
```

To reproduce the paper's tables without re-training, run `predictions/verify_tables.py`
(recomputes Table 2 and Table 3 R2/RMSE/MAE from the released per-model predictions).
To re-train, use `4_test/reproduce.py` (proposed model + ablations) and
`supplementary_experiments/run_experiments.py` (Tables S6/S7). The conventional
ML and sequence baselines in Table 2 are released as predictions only (no training
script is bundled for them).

Pipeline: **① integrated dataset → ② model inputs → ③ model → ④ train & test.**

```
raw UFS files
  └─[1_integrated_dataset]→ sample_df_v3_imputed.csv   (the "integrated dataset")
       └─[2_input_dataset]→ X0.npy / X1.npz / y.npy     (PC3_CL6/)
            └─[3_model] defines the network
                 └─[4_test]→ R2 / RMSE / MAE on the 348-sample test set
```

Each stage has its own `README.md`. The dataset is bundled in `PC3_CL6/`, so you
can start at **any** stage: to just reproduce the numbers, go straight to
`4_test/`; stages 1-2 document (and can regenerate) how `PC3_CL6/` was built.

## Install
```
pip install -r requirements.txt
```
A GPU is recommended for stages 3-4 (CPU training is slow). The manuscript used
TensorFlow 2.10 with DirectML on an RTX 4090; training is non-deterministic
(±~0.01 R²).

## Reproduce the paper's numbers

**Exact, no training.** The manuscript's six-seed means are recomputed directly
from the released per-seed predictions in `supplementary_experiments/paired_preds/`
(and `per_seed_r2.csv`):

| variant | R² (mean ± SD) | best | RMSE (g/L) |
|---------|----------------|------|------------|
| x0 (representative sequence) | 0.777 ± 0.008 | 0.788 | 0.054 |
| x1 (spiral image)            | 0.572 ± 0.022 | 0.595 | 0.075 |
| **x0x1 (proposed)**          | **0.781 ± 0.015** | **0.806** | **0.053** |

Each variant's PCA–K-means representation is regenerated per seed, so the ±SD
includes representation-seed variation. `predictions/verify_tables.py` recomputes
the single representative run per model (proposed R² = 0.789) next to these means.

**Retrain (stage 4).**
```
cd 4_test
python reproduce.py            # uses ../PC3_CL6 by default
```
`reproduce.py` retrains `x0`, `x1` and `x0x1` on the single bundled representation
(`PC3_CL6`) over six seeds — the manuscript's *fixed-representation* setting. The
retrained proposed model therefore reproduces the fixed-representation value
reported in the paper, R² ≈ 0.790 (SD ≈ 0.005), rather than the headline
R² = 0.781 ± 0.015, which additionally averages over representation seeds
(regenerated per seed; those tensors are regenerable from stages 1–2 and are not
bundled). The image-only `x1` is representation-independent (≈ 0.572 either way).
Training is non-deterministic (±~0.01 R²).

RMSE follows RMSE² = (1 − R²)·Var(y), Var(y) = 0.01304 (common test vector).

## Data
`PC3_CL6/` (also released; see the manuscript Data & code availability
statement): `X0.npy` (n,112,23), `X1.npz` (n,112,168,7 uint8 spiral image,
compressed — load with `np.load("X1.npz")["X1"]`), `y.npy` (AFDW g/L),
`sample_ids.npy`, and `all_assignment.csv` (sample_index, sampleID, split).
n = 1,753 (1,405 train, 348 test).

The long-format integrated series (`sample_df_v3_imputed.csv`, ~230 MB) and the
K-means-seed `X0_seed*.npy` variants are **not** bundled: they are regenerable
intermediates (stages 1–2) and are not needed to reproduce the tables from the
bundled tensors. The raw ATP³ UFS files are obtained from the source dataset
reference, not redistributed here.

## Notes
- The held-out test split is never used for model or configuration selection.
- No post-prediction correction is applied; predictions are evaluated directly.
- Baselines (RF, GBM, SVR, KNN, MLP, 1D CNN, TCN, CNN+attention, Transformer) are
  standard scikit-learn/Keras models on the same split; omitted here to keep the
  package focused on the proposed method and its ablation.
