# Stage 2 — 입력 데이터셋 생성 (model inputs)

Integrated dataset (`sample_df_v3_imputed.csv`) → the two model-ready tensors.
Output: **`X0.npy`, `X1.npy`, `y.npy`** (+ `sample_ids.npy`, assignment CSVs) in
`PC3_CL6/`.

```
preprocess.py         entry point (integrated CSV -> tensors)
preprocess_core.py    all preprocessing: outlier removal, split, PCA-K-means (X0)
build_spiral7ch.py    seven-channel polar-spiral image encoder (X1)
config.py             constants and paths for this stage (full config)
```

## What happens (preprocess_core.py)
1. **Target aggregation** per `sampleID` by the median (`aggregate_target_for_sample`).
2. **Outlier removal** — IQR filtering (`fit_iqr_bounds`), 1,821 → 1,753 samples,
   fitted on the training partition (leakage-safe).
3. **Split** — stratified train/val/test (`make_ufs_target_*_split`), frozen and
   shared by every model.
4. **QuantileTransformer** mapping features to a normal-score scale, fitted on the
   training partition only.
5. **X0 (representative sequence)** — fixed-length sequence (`repeat_and_trim`) +
   **PCA (3 components)** augmentation + **K-means (6 clusters, n_init=5, seed 46)**
   (`build_cluster_patterns`) → `(112, 23)` per sample.
6. **X1 (spiral image)** — `build_spiral7ch.py`: each of the 7 sensors on its own
   channel, placed at polar angle = hour-of-day and radius = observation order, scaled
   by per-sensor 2–98th percentiles fitted on the training samples, stored as
   uint8 0–255 → `(112, 168, 7)` per sample.

## Run
```
python preprocess.py          # reads the integrated CSV, writes PC3_CL6/ tensors
```
Paths are set in `config.py` (`RAW_DATA_CSV_PATH`, `DATASET_DIR`) and assume the
original project layout — adjust to your local paths. To regenerate only the
spiral image:
```
python build_spiral7ch.py --help
```
To skip this stage, use the tensors already bundled in `../PC3_CL6/`.
