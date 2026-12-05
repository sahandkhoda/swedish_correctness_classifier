
"""
SCALA CONFIGURATION

Contains all settings specific to the ScaLA dataset.
"""

from utils.directories import ROOT_DIR, DATA_DIR


# ============================================================
# 1. DATASET PATHS
# ============================================================

DATA_DIR = (
    DATA_DIR / "scala"
)

TRAIN_FILE = (
    DATA_DIR / "train-00000-of-00001.parquet"
)

VALIDATION_FILE = (
    DATA_DIR / "val-00000-of-00001.parquet"
)

FULL_TRAIN_FILE = (
    DATA_DIR / "full_train-00000-of-00001.parquet"
)

TEST_FILE = (
    DATA_DIR / "test-00000-of-00001.parquet"
)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

MODEL = (
    ROOT_DIR / "svr_dir" / "svr_scala.joblib"
)


# ============================================================
# 3. PREDICTION CONFIGURATION
# ============================================================

OUTPUT_SCORES = (
    ROOT_DIR / "scores_dir" / "scores_scala.jsonl"
)

SCORE_THRESHOLD = 0.5


# ============================================================
# 4. TRAINING CONFIGURATION
# ============================================================

BETA = 1.0

VALIDATION_SIZE = 0.2