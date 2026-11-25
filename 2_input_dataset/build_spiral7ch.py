"""7-channel spiral image: each of the 7 time-varying sensors gets its OWN channel
(no RGB color mixing), rasterized on a polar spiral. -> X1_spiral7.npy (112x168x7).
Direct numpy rasterizer (no matplotlib): angle=hour-of-day, radius=observation order,
per-sensor intensity = globally-scaled value. Feed as X1 to the model (--model x0x1);
the 2D-CNN's first conv takes 7 input channels automatically.
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); SCRIPT_DIR = os.path.dirname(HERE)
sys.path.insert(0, SCRIPT_DIR)
import config as C

DATA = os.path.join(SCRIPT_DIR, "PC3_CL6")
CSV = os.path.join(SCRIPT_DIR, "PC3_CL6", "sample_df_v3_imputed.csv")
SENSORS = list(C.SENSOR_FEATURES)                 # 7
H, W = C.IMAGE_HEIGHT, C.IMAGE_WIDTH              # 112, 168
NCH = len(SENSORS)
CY, CX, RAD = H / 2.0, W / 2.0, min(H, W) / 2.0 - 2
STAMP = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]  # 3x3 dot


def sample_image(g, lo, hi):
    hour = g["Hour"].to_numpy(float) + g.get("Minute", pd.Series(np.zeros(len(g)))).to_numpy(float) / 60.0
    theta = 2 * np.pi * (hour / 24.0)
    t = np.arange(len(g), dtype=float); r = t / max(t.max(), 1.0)
    px = np.clip((CX + r * RAD * np.cos(theta)).astype(int), 0, W - 1)
    py = np.clip((CY + r * RAD * np.sin(theta)).astype(int), 0, H - 1)
    vals = np.clip((g[SENSORS].to_numpy(float) - lo) / (hi - lo + 1e-8), 0, 1) * 255.0
    img = np.zeros((H, W, NCH), np.float32)
    for dy, dx in STAMP:
        yy = np.clip(py + dy, 0, H - 1); xx = np.clip(px + dx, 0, W - 1)
        for c in range(NCH):
            np.maximum.at(img[:, :, c], (yy, xx), vals[:, c])
    return img.astype(np.uint8)


def generate(dataset_dir=DATA, csv_path=CSV, as_x1=False):
    """Render 7-channel spiral X1 for the dataset's sample_ids -> X1_spiral7.npy.
    as_x1=True also installs it as the official X1.npy. Deterministic given
    sample_ids + csv."""
    sids = np.load(os.path.join(dataset_dir, "sample_ids.npy"), allow_pickle=True).astype(str)
    d = pd.read_csv(csv_path, low_memory=False); d["sampleID"] = d["sampleID"].astype(str)
    for c in SENSORS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # leakage-safe per-sensor scale: fit the 2-98 percentiles on TRAINING samples only
    # (test rows must not influence the image scaling). Falls back to all rows if the
    # split file is absent.
    split_path = os.path.join(dataset_dir, "all_assignment.csv")
    if os.path.exists(split_path):
        a = pd.read_csv(split_path)
        train_ids = set(a.loc[a["split"].astype(str).ne("test"), "sampleID"].astype(str))
        Mtr = d.loc[d["sampleID"].isin(train_ids), SENSORS].to_numpy(float)
    else:
        Mtr = d[SENSORS].to_numpy(float)
    lo = np.nanpercentile(Mtr, 2, axis=0); hi = np.nanpercentile(Mtr, 98, axis=0)  # train-only scale
    groups = {k: v for k, v in d.groupby("sampleID")}
    out = np.zeros((len(sids), H, W, NCH), np.uint8); miss = 0
    for i, sid in enumerate(sids):
        g = groups.get(sid)
        if g is None: miss += 1; continue
        out[i] = sample_image(g, lo, hi)
        if (i + 1) % 400 == 0: print("  %d/%d" % (i + 1, len(sids)))
    np.save(os.path.join(dataset_dir, "X1_spiral7.npy"), out)
    print("wrote X1_spiral7.npy", out.shape, "| 7 channels (1/sensor) | missing", miss)
    if as_x1:
        np.savez_compressed(os.path.join(dataset_dir, "X1.npz"), X1=out)
        print("installed spiral as official X1.npz")
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DATA)
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--as-x1", action="store_true", help="also install as official X1.npy")
    a = ap.parse_args()
    generate(a.dataset, a.csv, a.as_x1)


if __name__ == "__main__":
    main()
