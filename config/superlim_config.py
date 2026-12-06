"""
SUPERLIM CONFIGURATION

Contains all settings specific to the SuperLim dataset.
"""

from utils.directories import ROOT_DIR, DATA_DIR


# ============================================================
# 1. DATASET PATHS
# ============================================================

DATA_DIR = (
    DATA_DIR / "dalaj-ged-superlim"
)

TRAIN_FILE = (
    DATA_DIR / "dalaj-ged-superlim_train.jsonl"
)

DEV_FILE = (
    DATA_DIR / "dalaj-ged-superlim_dev.jsonl"
)

TEST_FILE = (
    DATA_DIR / "dalaj-ged-superlim_test.jsonl"
)


# ============================================================
# 2. MODEL CONFIGURATION
# ============================================================

MODEL = (
    ROOT_DIR / "svr_dir" / "svr_superlim.joblib"
)


# ============================================================
# 3. PREDICTION CONFIGURATION
# ============================================================

OUTPUT_SCORES = (
    ROOT_DIR / "scores_dir" / "scores_superlim.jsonl"
)

SCORE_THRESHOLD = 0.5


# ============================================================
# 4. TRAINING CONFIGURATION
# ============================================================

BETA = 1.0
