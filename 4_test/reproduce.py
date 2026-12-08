"""Reproduce the manuscript's matched evaluation of the proposed model and the
representation ablation (Table 2 proposed row + Table 3).

Loads the frozen dataset tensors and the common held-out split, trains each
variant over the six matched seeds under identical conditions, and reports R2,
RMSE and MAE in original units (g/L) on the 348-sample test vector.

    python reproduce.py --data-dir <DATA> [--variants x0x1 x0 x1]

Trains on the single bundled representation (PC3_CL6), i.e. the fixed-representation
setting. Expected (DirectML/GPU seed noise +/- ~0.01):
    x1 ~ 0.572 ,  x0 ~ 0.78 ,  x0x1 (proposed) ~ 0.790  (SD ~0.005; the
    fixed-representation value reported in the paper).
The headline six-seed R2 = 0.781 +/- 0.015 regenerates the representation per seed
and is recomputed from the released per-seed predictions (see
../predictions/verify_tables.py and ../supplementary_experiments/paired_preds/).
"""
import argparse
import os
import gc
import numpy as np
import pandas as pd
import tensorflow as tf

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "3_model"))
from config import EVAL_SEEDS, EPOCHS, BATCH_SIZE
from model import build_variant, set_seed


def metrics(y_true, y_pred):
    yt = np.asarray(y_true, float).reshape(-1)
    yp = np.asarray(y_pred, float).reshape(-1)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))
    bias = float(np.mean(yp - yt))
    return {"r2": r2, "rmse_gL": rmse, "mae_gL": mae, "bias_gL": bias}


def load_data(data_dir):
    X0 = np.load(os.path.join(data_dir, "X0.npy"))
    _x1 = os.path.join(data_dir, "X1.npz")
    X1 = np.load(_x1)["X1"] if os.path.exists(_x1) else np.load(os.path.join(data_dir, "X1.npy"))
    y = np.load(os.path.join(data_dir, "y.npy")).reshape(-1).astype(np.float32)
    sids = np.load(os.path.join(data_dir, "sample_ids.npy"), allow_pickle=True).astype(str)
    a = pd.read_csv(os.path.join(data_dir, "all_assignment.csv"))
    a["sample_index"] = a["sample_index"].astype(int)
    assert np.all(sids[a["sample_index"].to_numpy()] == a["sampleID"].astype(str).to_numpy()), "split/ids mismatch"
    tr = a.loc[a["split"].ne("test"), "sample_index"].to_numpy(int)   # train + val = train_full
    te = a.loc[a["split"].eq("test"), "sample_index"].to_numpy(int)
    assert not (set(tr) & set(te)), "train/test overlap"
    return X0, X1, y, sids, tr, te


def inputs(kind, X0, X1, idx):
    # X0 as float32; X1 (uint8 0-255 spiral image) normalized to [0,1] by /255
    x0 = X0[idx].astype("float32")
    x1 = X1[idx].astype("float32") / 255.0
    if kind == "x0":
        return x0
    if kind == "x1":
        return x1
    return [x0, x1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="../PC3_CL6")
    ap.add_argument("--variants", nargs="+", default=["x0", "x1", "x0x1"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(EVAL_SEEDS))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    args = ap.parse_args()

    if not tf.config.list_physical_devices("GPU"):
        print("WARNING: no GPU found; training on CPU will be slow.")
    X0, X1, y, sids, tr, te = load_data(args.data_dir)
    print("X0=%s X1=%s | train=%d test=%d" % (X0.shape, X1.shape, len(tr), len(te)))

    rows = []
    for kind in args.variants:
        r2s, rmses, maes = [], [], []
        for s in args.seeds:
            set_seed(s)
            m = build_variant(kind, X0.shape[1:], X1.shape[1:])
            m.fit(inputs(kind, X0, X1, tr), y[tr], epochs=args.epochs,
                  batch_size=BATCH_SIZE, verbose=0, shuffle=True)
            yp = m.predict(inputs(kind, X0, X1, te), verbose=0).reshape(-1)
            r = metrics(y[te], yp)
            r2s.append(r["r2"]); rmses.append(r["rmse_gL"]); maes.append(r["mae_gL"])
            print("  %-4s seed=%-4d R2=%.4f RMSE=%.4f MAE=%.4f" % (kind, s, r["r2"], r["rmse_gL"], r["mae_gL"]))
            del m; tf.keras.backend.clear_session(); gc.collect()
        r2s = np.array(r2s)
        rows.append({"variant": kind, "R2_mean": r2s.mean(), "R2_sd": r2s.std(),
                     "R2_best": r2s.max(), "RMSE_gL": np.mean(rmses), "MAE_gL": np.mean(maes)})
        print("%-4s  R2=%.3f +/- %.3f (best %.3f) | RMSE=%.3f | MAE=%.3f" %
              (kind, r2s.mean(), r2s.std(), r2s.max(), np.mean(rmses), np.mean(maes)))
    df = pd.DataFrame(rows)
    df.to_csv("reproduce_results.csv", index=False)
    print("\n=== summary (saved reproduce_results.csv) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
