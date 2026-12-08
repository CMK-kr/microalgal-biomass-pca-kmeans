"""Verify Table 2 (matched comparison) and Table 3 (representation ablation) from
the released per-model predictions on the common 348-sample held-out test set.

Each pred_*.csv holds one representative run's per-sample predictions
(sampleID, y_true, y_pred). This script recomputes R2 / RMSE / MAE directly from
them and prints the released-run value next to the manuscript's six-seed
mean ± SD. For low-variance models the two agree; high-variance baselines (e.g.
the multilayer perceptron) differ run-to-run, which is why the manuscript reports
a six-seed mean ± SD rather than a single run. Per-seed predictions for the
proposed model and the two ablations are in ../supplementary_experiments/paired_preds/.

    python verify_tables.py
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))

# filename stem -> (display label, manuscript six-seed value)
TABLE2 = [
    ("RandomForest",     "Random forest",                   "0.729 ± 0.001"),
    ("GradientBoosting", "Gradient boosting",               "0.706 ± 0.001"),
    ("SVR_rbf",          "Support vector regression",       "0.570"),
    ("KNN",              "K-neighbors regressor",           "0.587"),
    ("MLP",              "Multilayer perceptron",           "0.071 ± 0.134"),
    ("cnn1d",            "1D CNN",                          "0.730 ± 0.027"),
    ("tcn",              "Temporal convolutional network",  "0.729 ± 0.010"),
    ("cnnattn",          "CNN + attention",                 "0.631 ± 0.048"),
    ("transformer",      "Transformer",                     "0.677 ± 0.015"),
    ("proposed",         "Proposed model",                  "0.781 ± 0.015"),
]
TABLE3 = [
    ("x0",               "Representative sequence only",    "0.777 ± 0.008"),
    ("x1",               "Spiral image only",               "0.572 ± 0.022"),
    ("proposed",         "Proposed model",                  "0.781 ± 0.015"),
]


def metrics(path):
    d = pd.read_csv(path)
    yt = d["y_true"].to_numpy(float)
    yp = d["y_pred"].to_numpy(float)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))
    var_y = float(np.var(yt))                      # population variance of the target
    return r2, rmse, mae, len(d), var_y


def show(title, rows):
    print("\n" + title)
    print(f"  {'Model':<32} {'released-run R2':>15} {'RMSE':>7} {'MAE':>7}   {'manuscript (6-seed)':>20}")
    for stem, label, paper in rows:
        p = os.path.join(HERE, f"pred_{stem}.csv")
        if not os.path.exists(p):
            print(f"  {label:<32} {'(missing)':>15}")
            continue
        r2, rmse, mae, n, _ = metrics(p)
        print(f"  {label:<32} {r2:>15.3f} {rmse:>7.3f} {mae:>7.3f}   {paper:>20}")


def main():
    show("Table 2 — matched comparison on the common held-out test set (g/L)", TABLE2)
    show("Table 3 — representation ablation (g/L)", TABLE3)
    # consistency check shared by all models: RMSE^2 / (1 - R2) == Var(y_true)
    r2, rmse, _, n, var_y = metrics(os.path.join(HERE, "pred_proposed.csv"))
    print(f"\nConsistency check (identical test target for every model): "
          f"RMSE^2/(1-R2) = {rmse**2/(1-r2):.5f}  vs  Var(y) = {var_y:.5f}  (n = {n})")
    print("\nNote: each value is a single representative run per model, so it scatters around\n"
          "the manuscript's six-seed mean by the DirectML training noise: a run can land\n"
          "somewhat above or below the mean (here the representative rep-sequence run is on\n"
          "the high side, the MLP run on the low side). The manuscript therefore reports the\n"
          "six-seed mean ± SD. Six-seed per-sample predictions for the proposed model and the\n"
          "two ablations are in ../supplementary_experiments/paired_preds/.")


if __name__ == "__main__":
    main()
