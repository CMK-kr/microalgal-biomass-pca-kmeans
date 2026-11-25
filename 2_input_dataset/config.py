import os
from pathlib import Path


CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CURRENT_DIR.parent

MODE_NAME = "build"
ARTIFACT_ROOT = CURRENT_DIR / "artifacts" / MODE_NAME
DATA_ROOT = ARTIFACT_ROOT / "data"
OUTPUT_ROOT = ARTIFACT_ROOT / "outputs"

N_COMPONENTS = 3
N_CLUSTERS = 6
TAG = "PC{}_CL{}".format(N_COMPONENTS, N_CLUSTERS)

DATASET_DIR = DATA_ROOT / TAG
RAW_DATA_CSV_PATH = Path(os.environ.get("UFS_SAMPLE_CSV", PROJECT_DIR / "sample_df.csv"))

DEFAULT_REPRO_TRAIN_ASSIGNMENT = DATASET_DIR / "train_assignment.csv"
DEFAULT_REPRO_VAL_ASSIGNMENT = DATASET_DIR / "val_assignment.csv"
DEFAULT_REPRO_TRAIN_FULL_ASSIGNMENT = DATASET_DIR / "train_full_assignment.csv"
DEFAULT_REPRO_TEST_ASSIGNMENT = DATASET_DIR / "test_assignment.csv"
DEFAULT_REPRO_OUTPUT_DIR = OUTPUT_ROOT / "final_model"

SAMPLE_ID_COLUMN = "sampleID"
TARGET_COLUMN = "AFDW..g.L."

# NOTE: these redundant columns are informationally jointly-redundant (a 13-feature
# tabular RF matches the 20-feature RF on the identical test set: 0.770 vs 0.767),
# BUT they are NOT droppable from THIS pipeline: removing them shrinks the PCA(3)+
# KMeans(6) representative-sequence (X0) input channels 17->11 and the DL x0 model
# degrades 0.79 -> 0.69 (below the RF baseline). The redundancy does representational
# work for the compression even though it carries no independent information.
# Keep 20 for the DL model; report the 13-feature RF parsimony in SI. (2026-09-18)
CATEGORICAL_COLUMNS = ("SiteID", "PondID", "StrainID")
SENSOR_FEATURES = (
    "pH",
    "GlobalLightEnergy(W.m2)",
    "Sal (g.L)",
    "Cond (mS.cm)",
    "Temp (C)",
    "DO (mg.L)",
    "DO (%sat)",
)
DATE_FEATURES = ("Year", "Month", "Day", "Hour")
STATIC_FEATURES = (
    "time.between.harvests.days",
    "Harvest.",
    "Depth.cm",
    "NO3.mg.L",
    "P.mg.L",
    "N.P.ratio",
)

PCA_INPUT_COLUMNS = list(SENSOR_FEATURES + DATE_FEATURES + STATIC_FEATURES)
BASE_INPUT_COLUMNS = PCA_INPUT_COLUMNS + list(CATEGORICAL_COLUMNS)

FIXED_SEQ_LEN = 6080
OUT_LEN = 112
IMAGE_WIDTH = 168
IMAGE_HEIGHT = 112
IMAGE_DPI = 300

TEST_SIZE = 0.20
VAL_SIZE = 0.16
SPLIT_SEED = 46
PREPROCESS_SEED = SPLIT_SEED
VAL_SPLIT_SEED = 146
N_BINS = 5
UFS_TARGET_SPLIT_SEED = None

COVARIATE_SPLIT_NUMERIC_COLUMNS = list(PCA_INPUT_COLUMNS)
COVARIATE_SPLIT_CATEGORICAL_COLUMNS = list(CATEGORICAL_COLUMNS)
COVARIATE_SPLIT_PCA_COMPONENTS = 3
COVARIATE_SPLIT_CLUSTERS = 6
COVARIATE_SPLIT_CANDIDATE_SEED_COUNT = 80
SPLIT_CANDIDATE_SEED_COUNT = COVARIATE_SPLIT_CANDIDATE_SEED_COUNT
UFS_PRIMARY_SPLIT_WEIGHT = 10.0

DISTRIBUTION_WEIGHT_PCA_COMPONENTS = 3
DISTRIBUTION_WEIGHT_CLUSTERS = 6
DISTRIBUTION_WEIGHT_SEED = 46

OUTLIER_FEATURE_COLUMNS = list(SENSOR_FEATURES) + list(STATIC_FEATURES) + list(DATE_FEATURES)
OUTLIER_COLUMNS = list(OUTLIER_FEATURE_COLUMNS)

MAX_TRAINABLE_PARAMS = 4_050_000
MODEL_MANIFEST_NAME = "model_manifest.json"

# Single proposed model sized to ~4.0M trainable params (uniform x1.085 scale of
# the tuned widths). Analytic count = 4,000,535 at X0=(112,23), X1=(112,168,3),
# under MAX_TRAINABLE_PARAMS. Verify by counting the built model's trainable parameters.
# Original tuned widths (~3.40M) are kept as REFERENCE_CONFIG in param_count.py.
MODEL_BASE_PARAMS = {
    "x0_dense1": 238,
    "x0_dense2": 280,
    "x0_dense3": 256,
    "x0_dense4": 148,
    "x0_conv1": 113,
    "x0_conv2": 156,
    "x0_conv3": 127,
    "x0_conv4": 166,
    "x0_attn_hidden": 16,
    "x0_attn_channels": 137,
    "x0_proj": 145,
    "x1_conv1": 176,
    "x1_conv2": 229,
    "x1_conv3": 158,
    "x1_conv4": 102,
    "x1_attn_hidden": 18,
    "x1_attn_channels": 116,
    "x1_proj": 144,
}
BEST_PARAMS = dict(MODEL_BASE_PARAMS, dropout=0.12670048866458633, lr=0.0005150238281333329)

# Proposed model = a single ~4M-parameter dual-branch network (not an ensemble).
# This is former member_01's training recipe with MODEL_BASE_PARAMS sized to
# ~4.00M (4,000,535) trainable params, within the MAX_TRAINABLE_PARAMS cap.
FINAL_MODEL = {
    "member_id": "single_model",
    "seed": 48,
    "epochs": 70,
    "params": dict(BEST_PARAMS, loss_type="mae"),
    "sample_weight_mode": "covariate_cluster",
    "sample_weight_strength": 0.14019649914873092,
    "sample_weight_max": 2.2873194810411013,
    "prediction_correction": "linear",
    "correction_strength": 0.4378183238617759,
}
