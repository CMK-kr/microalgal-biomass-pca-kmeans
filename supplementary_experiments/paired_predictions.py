# -*- coding: utf-8 -*-
"""Regenerate per-seed, per-sample predictions for x0x1 (proposed), x0 (rep-seq),
and x1 (spiral) over the six matched seeds, for paired significance tests
(seed-level and sample-level). Uses the released model (build_variant) and the
frozen dataset/split. Writes one CSV per (variant, seed) plus per_seed_r2.csv.
"""
import os, sys, gc, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np, pandas as pd, tensorflow as tf

HERE = os.path.dirname(os.path.abspath(__file__))
REPRO = os.path.join(HERE, "..")
sys.path.insert(0, os.path.join(REPRO, "3_model"))
from config import EVAL_SEEDS, EPOCHS, BATCH_SIZE
from model import build_variant, set_seed

DATA = os.path.join(REPRO, "PC3_CL6")
OUT = os.path.join(HERE, "paired_preds"); os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(HERE, "rerun_paired.log"), "a", encoding="utf-8")
def P(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

P("TF", tf.__version__, "GPU", [g.name for g in tf.config.list_physical_devices("GPU")] or "NONE")

X0 = np.load(os.path.join(DATA, "X0.npy"))
_x1 = os.path.join(DATA, "X1.npz")
X1 = np.load(_x1)["X1"] if os.path.exists(_x1) else np.load(os.path.join(DATA, "X1.npy"))
y = np.load(os.path.join(DATA, "y.npy")).reshape(-1).astype(np.float32)
sids = np.load(os.path.join(DATA, "sample_ids.npy"), allow_pickle=True).astype(str)
a = pd.read_csv(os.path.join(DATA, "all_assignment.csv")); a["sample_index"] = a["sample_index"].astype(int)
tr = a.loc[a["split"].ne("test"), "sample_index"].to_numpy(int)
te = a.loc[a["split"].eq("test"), "sample_index"].to_numpy(int)
P("X0=%s X1=%s train=%d test=%d" % (X0.shape, X1.shape, len(tr), len(te)))

def feed(kind, idx):
    x0 = X0[idx].astype("float32"); x1 = X1[idx].astype("float32") / 255.0
    return x0 if kind == "x0" else (x1 if kind == "x1" else [x0, x1])

def r2(yt, yp):
    yt = np.asarray(yt, float); yp = np.asarray(yp, float)
    return 1.0 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)

rows = []
for kind in ["x0x1", "x0", "x1"]:
    for s in EVAL_SEEDS:
        fn = os.path.join(OUT, "pred_%s_s%d.csv" % (kind, s))
        if os.path.exists(fn):
            d = pd.read_csv(fn); rows.append({"variant": kind, "seed": s, "r2": r2(d.y_true, d.y_pred)})
            P("skip", kind, s); continue
        t0 = time.time(); set_seed(s)
        m = build_variant(kind, X0.shape[1:], X1.shape[1:])
        m.fit(feed(kind, tr), y[tr], epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0, shuffle=True)
        yp = m.predict(feed(kind, te), verbose=0).reshape(-1)
        rr = r2(y[te], yp)
        pd.DataFrame({"sampleID": sids[te], "y_true": y[te], "y_pred": yp}).to_csv(fn, index=False)
        rows.append({"variant": kind, "seed": s, "r2": rr})
        P("  %-4s seed=%-4d R2=%.4f t=%.0fs" % (kind, s, rr, time.time() - t0))
        del m; tf.keras.backend.clear_session(); gc.collect()

df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, "per_seed_r2.csv"), index=False)
piv = df.pivot(index="seed", columns="variant", values="r2")
P("\n=== per-seed R2 ===\n" + piv.to_string())
P("=== mean ===\n" + piv.mean().to_string())
open(os.path.join(HERE, "DONE_paired.txt"), "w").write(time.strftime("%Y-%m-%d %H:%M:%S"))
P("ALL DONE")
