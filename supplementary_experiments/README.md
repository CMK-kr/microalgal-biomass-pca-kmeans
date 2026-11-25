# Supplementary experiments

Two re-trained analyses that back the supplementary tables. They cannot be
produced from the released aggregate metrics, so they are regenerated here from
the frozen dataset/split in `../PC3_CL6/` with the released model (`../3_model/`).

```
run_experiments.py      external-split generalization (-> Table S7)
                        + feature-group ablation       (-> Table S6)
paired_predictions.py   per-seed, per-sample predictions for the paired tests
results/                external_splits.csv, feature_group_ablation.csv (+summary)
paired_preds/           pred_<variant>_s<seed>.csv  (x0x1 / x0 / x1, six seeds)
per_seed_r2.csv         six-seed R2 per variant (from paired_predictions.py)
```

## Run

```
# external splits + feature-group ablation
python run_experiments.py --data-dir ../PC3_CL6 --experiments external_splits feature_group --out results

# per-seed predictions for the paired significance tests
python paired_predictions.py
```

A GPU is recommended (the manuscript used TensorFlow 2.10 with DirectML on an
RTX 4090); training is non-deterministic (±~0.01 R²), so re-run numbers match the
reported means within that noise.

## What they show

- **external_splits** — leave-one-site-out, leave-one-campaign-out, and a
  chronological split. The proposed model, the representative-sequence model, and
  a Ridge baseline all degrade similarly on held-out domains, indicating the
  transfer limit is intrinsic to the data (distribution shift), not model-specific.
- **feature_group** — restricting the representative-sequence input to environment
  sensors (R² ≈ 0.38), to metadata + operational channels (R² ≈ 0.77), or to the
  full input (R² ≈ 0.78), showing that operational and site/strain context carries
  most of the in-distribution signal.
