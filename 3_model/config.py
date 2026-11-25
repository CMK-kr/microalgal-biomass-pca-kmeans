"""Minimal configuration for reproducing the manuscript experiments.

Only the constants needed to build the spiral image (X1), the dual-branch model,
and the training/evaluation loop are kept here. Values match the released
pipeline.
"""

# ---- columns ----
SAMPLE_ID_COLUMN = "sampleID"
TARGET_COLUMN = "AFDW..g.L."                       # AFDW in g/L (one value per sample)

SENSOR_FEATURES = (                                # 7 time-varying sensors -> spiral X1 channels
    "pH",
    "GlobalLightEnergy(W.m2)",
    "Sal (g.L)",
    "Cond (mS.cm)",
    "Temp (C)",
    "DO (mg.L)",
    "DO (%sat)",
)

# ---- representation dimensions ----
N_COMPONENTS = 3          # PCA components appended per sample (X0)
N_CLUSTERS = 6            # K-means clusters per sample (X0)
OUT_LEN = 112             # representative-sequence / image height
IMAGE_HEIGHT = 112
IMAGE_WIDTH = 168
PREPROCESS_SEED = 46      # PCA / K-means / split seed

# ---- spiral scaling ----
SPIRAL_PLO = 2.0          # per-sensor lower percentile (fit on TRAIN only)
SPIRAL_PHI = 98.0

# ---- training ----
EVAL_SEEDS = (48, 123, 7, 314, 99, 202)           # six matched seeds (Table 2/3)
EPOCHS = 70
BATCH_SIZE = 32

# ---- model widths (single ~4.0M-parameter dual-branch network) ----
MODEL_BASE_PARAMS = {
    "x0_dense1": 238, "x0_dense2": 280, "x0_dense3": 256, "x0_dense4": 148,
    "x0_conv1": 113, "x0_conv2": 156, "x0_conv3": 127, "x0_conv4": 166,
    "x0_attn_hidden": 16, "x0_attn_channels": 137, "x0_proj": 145,
    "x1_conv1": 176, "x1_conv2": 229, "x1_conv3": 158, "x1_conv4": 102,
    "x1_attn_hidden": 18, "x1_attn_channels": 116, "x1_proj": 144,
}
BEST_PARAMS = dict(MODEL_BASE_PARAMS, dropout=0.12670048866458633,
                   lr=0.0005150238281333329, loss_type="mae")
