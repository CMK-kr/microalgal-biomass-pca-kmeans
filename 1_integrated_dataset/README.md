# Stage 1 — 통합 데이터 생성 (integrated dataset)

Raw ATP³ UFS files → one integrated, gap-filled dataset. Output:
**`sample_df_v3_imputed.csv`** (the "integrated dataset" in the manuscript).

```
rebuild_integrated.py   harvest-window integration (Eq 1-2)
impute_v2.py            leakage-safe missing-value completion
```
Both scripts are standalone (only `numpy`/`pandas`; no shared config).

## rebuild_integrated.py — integration
A harvest event is a row of `summary.combined` with a valid `AFDW..g.L.`; its
window is `[End − time.between.harvests.days, End]`. Instrumentation sensor rows
of the same `(ExperimentID, SiteID, PondID)` within the window are attached,
together with daily-weather `GlobalLightEnergy` and the harvest's operational
fields. Instrumentation is discovered by **ExperimentID content**, not by
filename, so non-standard files (e.g. the UFS-4/SEP102014 experiment) are
recovered. Replicate AFDW measurements within a harvest are aggregated by the
**median** (one target per `sampleID`). → `sample_df_v2`.

## impute_v2.py — imputation
Three stages: (i) recover real values from the daily weather/instrumentation
files (GLE, water temperature); (ii) within-sample linear interpolation of short
gaps (leakage-free, validated by mask-and-restore, per-sensor RMSE < 2%);
(iii) residual whole-missing values filled by a linear air-temperature proxy
(slope 0.81, intercept 3.20; r ≈ 0.76) and site-by-month medians, flagged.
Stages (i)-(ii) add no leakage; the learned climate fills in (iii) are fitted
once here, at dataset construction. → **`sample_df_v3_imputed.csv`**.

## Run
```
python rebuild_integrated.py --raw-dir <ATP3_UFS_raw> --out sample_df_v2.csv
python impute_v2.py                       # -> sample_df_v3_imputed.csv
```
Raw ATP³ UFS files come from the source dataset (manuscript ref. [8]). The
resulting `sample_df_v3_imputed.csv` is already bundled in `../PC3_CL6/`.

> Note: **outlier removal (IQR, 1,821 → 1,753 samples)** is applied at the start
> of Stage 2, where it is fitted leakage-safely on the training partition.
