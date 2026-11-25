"""Supplementary experiments: external-split generalization and feature-group ablation.

Two analyses that require re-training (they cannot be produced from the released
aggregate metrics):

  external_splits  Leave-one-site-out, leave-one-campaign-out, and a chronological
       split. For every fold we evaluate the proposed model (x0x1), the
       representative-sequence model (x0), and a simple Ridge baseline on the
       held-out domain, and report per-fold R2 / RMSE / MAE / n (and, for the
       chronological split, the train/test cutoff date). This shows whether
       transfer failure is model-specific or intrinsic to the data (distribution
       shift across campaigns / sites / seasons). -> Table S7.

  feature_group  Representative-sequence ablation by feature group (retrained per
       group):
         environment  = sensor channels only          (X0 ch 0-6)
         metadata_op  = date + operational + IDs       (X0 ch 7-19)
         full         = all channels                   (X0 ch 0-22)
       X0 channel layout (confirmed from the released tensor):
         0-6 sensors | 7-10 date | 11-16 operational | 17-19 Site/Pond/Strain | 20-22 PCA
       -> Table S6.

Run (GPU recommended; the manuscript used TF 2.10 DirectML, RTX 4090):
    python run_experiments.py --data-dir ../PC3_CL6 --experiments external_splits feature_group --out results

Smoke test (any Python with TF-CPU; 1 seed, 2 epochs, verifies the pipeline):
    python run_experiments.py --data-dir ../PC3_CL6 --smoke
"""
import argparse
import gc
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# model.py + config.py live in ../3_model
sys.path.insert(0, os.path.join(HERE, "..", "3_model"))

DEFAULT_DATA = os.path.join(HERE, "..", "PC3_CL6")
EVAL_SEEDS = (48, 123, 7, 314, 99, 202)
MONTHS = {m: i for i, m in enumerate(
    ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"], start=1)}

# X0 channel groups (see module docstring)
CH_SENSOR = list(range(0, 7))
CH_META_OP = list(range(7, 20))     # date + operational + categorical IDs


def metrics(y_true, y_pred):
    yt = np.asarray(y_true, float).reshape(-1)
    yp = np.asarray(y_pred, float).reshape(-1)
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - yt.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    mae = float(np.mean(np.abs(yt - yp)))
    return {"r2": r2, "rmse_gL": rmse, "mae_gL": mae, "n": int(yt.size)}


def parse_date(sample_id):
    """UFS-1_OCT172013_ASU_P1_2.0 -> pandas.Timestamp(2013-10-17); None if unparseable."""
    m = re.search(r"([A-Z]{3})(\d{1,2})(\d{4})", str(sample_id))
    if not m:
        return None
    mon, day, year = m.group(1), int(m.group(2)), int(m.group(3))
    if mon not in MONTHS:
        return None
    try:
        return pd.Timestamp(year=year, month=MONTHS[mon], day=day)
    except ValueError:
        return None


def load_data(data_dir):
    X0 = np.load(os.path.join(data_dir, "X0.npy"))
    _x1 = os.path.join(data_dir, "X1.npz")                         # spiral, 7ch uint8
    X1 = np.load(_x1)["X1"] if os.path.exists(_x1) else np.load(os.path.join(data_dir, "X1.npy"))
    y = np.load(os.path.join(data_dir, "y.npy")).reshape(-1).astype(np.float32)
    sids = np.load(os.path.join(data_dir, "sample_ids.npy"), allow_pickle=True).astype(str)
    a = pd.read_csv(os.path.join(data_dir, "all_assignment.csv"))
    a["sample_index"] = a["sample_index"].astype(int)
    assert np.all(sids[a["sample_index"].to_numpy()] == a["sampleID"].astype(str).to_numpy()), "id mismatch"
    meta = pd.DataFrame({"idx": np.arange(len(sids)), "sampleID": sids})
    parts = meta["sampleID"].str.split("_", expand=True)
    meta["campaign"] = meta["sampleID"].str.extract(r"(UFS-?\d)")
    meta["site"] = parts[2]
    meta["date"] = meta["sampleID"].map(parse_date)
    split = a.set_index("sample_index")["split"].reindex(meta["idx"]).to_numpy()
    meta["split"] = split
    return X0, X1, y, meta


def _img(a, idx):
    return (a[idx].astype("float32") / 255.0)


def train_eval(kind, tr, te, X0, y, seed, epochs, batch, X1=None, x0_mask=None):
    """kind: 'x0x1' | 'x0' | 'x1'. X1 is the spiral image tensor.
    x0_mask: optional boolean/0-1 array over X0 channels (zeros out excluded channels)."""
    import tensorflow as tf
    from model import build_variant, set_seed
    set_seed(seed)
    X0u = X0
    if x0_mask is not None:
        X0u = X0 * x0_mask.reshape(1, 1, -1).astype(X0.dtype)
    shape0 = X0u.shape[1:]
    shape1 = X1.shape[1:] if X1 is not None else None
    m = build_variant(kind, shape0, shape1)

    def feat(idx):
        x0 = X0u[idx].astype("float32")
        if kind == "x0":
            return x0
        xi = _img(X1, idx)
        if kind == "x1":
            return xi
        return [x0, xi]

    m.fit(feat(tr), y[tr], epochs=epochs, batch_size=batch, verbose=0, shuffle=True)
    yp = m.predict(feat(te), verbose=0).reshape(-1)
    r = metrics(y[te], yp)
    del m
    tf.keras.backend.clear_session()
    gc.collect()
    return r


def ridge_baseline(tr, te, X0, y):
    """Simple leakage-free baseline: Ridge on time-averaged X0 features."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    Xf = X0.mean(axis=1)                       # (n, 23) time-averaged
    sc = StandardScaler().fit(Xf[tr])
    rg = Ridge(alpha=1.0).fit(sc.transform(Xf[tr]), y[tr])
    yp = rg.predict(sc.transform(Xf[te]))
    return metrics(y[te], yp)


# --------------------------------------------------- external-split generalization
def run_external_splits(X0, X1, y, meta, seeds, epochs, batch, outdir):
    rows = []
    seed = seeds[0]  # one seed per external fold (transfer signal dominates seed noise)

    def nn_models(tr, te, tag, fold):
        for kind in ("x0x1", "x0"):
            r = train_eval(kind, tr, te, X0, y, seed, epochs, batch, X1=X1)
            rows.append({"split": tag, "fold": fold, "model": kind, "seed": seed, **r})
            print(f"  [{tag}] {fold:<16} {kind:<4} n={r['n']:4d} R2={r['r2']:+.3f} RMSE={r['rmse_gL']:.3f}")
        rb = ridge_baseline(tr, te, X0, y)
        rows.append({"split": tag, "fold": fold, "model": "ridge", "seed": -1, **rb})
        print(f"  [{tag}] {fold:<16} ridge n={rb['n']:4d} R2={rb['r2']:+.3f} RMSE={rb['rmse_gL']:.3f}")

    idx = meta["idx"].to_numpy()
    # leave-one-site-out
    for site in sorted(meta["site"].dropna().unique()):
        te = idx[(meta["site"] == site).to_numpy()]
        tr = idx[(meta["site"] != site).to_numpy()]
        if len(te) < 5 or len(tr) < 50:
            continue
        nn_models(tr, te, "leave_one_site_out", site)
    # leave-one-campaign-out
    for camp in sorted(meta["campaign"].dropna().unique()):
        te = idx[(meta["campaign"] == camp).to_numpy()]
        tr = idx[(meta["campaign"] != camp).to_numpy()]
        if len(te) < 5 or len(tr) < 50:
            continue
        nn_models(tr, te, "leave_one_campaign_out", camp)
    # chronological split (train earlier 70% by date, test later 30%)
    dvalid = meta.dropna(subset=["date"]).sort_values("date")
    if len(dvalid) > 50:
        cut = int(len(dvalid) * 0.70)
        cutoff = dvalid.iloc[cut]["date"]
        tr = dvalid.iloc[:cut]["idx"].to_numpy()
        te = dvalid.iloc[cut:]["idx"].to_numpy()
        nn_models(tr, te, "chronological", f"cutoff_{cutoff.date()}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "external_splits.csv"), index=False)
    print("  wrote external_splits.csv")
    return df


# ------------------------------------------------------------- feature-group ablation
def run_feature_group(X0, y, meta, seeds, epochs, batch, outdir):
    idx = meta["idx"].to_numpy()
    tr = idx[(meta["split"] != "test").to_numpy()]
    te = idx[(meta["split"] == "test").to_numpy()]
    nch = X0.shape[-1]
    masks = {
        "environment": np.isin(np.arange(nch), CH_SENSOR),
        "metadata_op": np.isin(np.arange(nch), CH_META_OP),
        "full": np.ones(nch, bool),
    }
    rows = []
    for name, mask in masks.items():
        for s in seeds:
            r = train_eval("x0", tr, te, X0, y, s, epochs, batch, x0_mask=mask.astype(np.float32))
            rows.append({"feature_group": name, "n_channels": int(mask.sum()), "seed": s, **r})
            print(f"  [feature_group] {name:<12} ch={int(mask.sum()):2d} seed={s:<4} R2={r['r2']:+.3f} RMSE={r['rmse_gL']:.3f}")
    df = pd.DataFrame(rows)
    agg = df.groupby("feature_group")["r2"].agg(["mean", "std", "max"]).reset_index()
    df.to_csv(os.path.join(outdir, "feature_group_ablation.csv"), index=False)
    agg.to_csv(os.path.join(outdir, "feature_group_ablation_summary.csv"), index=False)
    print("  wrote feature_group_ablation.csv (+summary)\n", agg.to_string(index=False))
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--experiments", nargs="+", default=["external_splits", "feature_group"],
                    choices=["external_splits", "feature_group"])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(EVAL_SEEDS))
    ap.add_argument("--epochs", type=int, default=70)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--smoke", action="store_true", help="1 seed, 2 epochs — pipeline check only")
    args = ap.parse_args()

    if args.smoke:
        args.seeds = [args.seeds[0]]
        args.epochs = 2

    os.makedirs(args.out, exist_ok=True)
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices("GPU")
        print("GPU:", gpus or "NONE (CPU — slow; a GPU is recommended for the full run)")
    except Exception as e:
        print("TF import warning:", e)

    X0, X1, y, meta = load_data(args.data_dir)
    print(f"X0={X0.shape} X1={X1.shape} "
          f"| sites={meta['site'].nunique()} campaigns={meta['campaign'].nunique()} "
          f"dated={meta['date'].notna().sum()}/{len(meta)}")

    if "external_splits" in args.experiments:
        print("\n=== external-split generalization ===")
        run_external_splits(X0, X1, y, meta, args.seeds, args.epochs, args.batch, args.out)
    if "feature_group" in args.experiments:
        print("\n=== representative-sequence feature-group ablation ===")
        run_feature_group(X0, y, meta, args.seeds, args.epochs, args.batch, args.out)
    print("\nDONE. Results in", args.out)


if __name__ == "__main__":
    main()
