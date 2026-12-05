
"""
SUPERLIM CONFIGURATION

Contains all settings specific to the SuperLim dataset.
"""

from config.common_config import ROOT_DIR, DATA_DIR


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
    ROOT_DIR / "svr" / "svr.joblib_superlim"
)


# ============================================================
# 3. PREDICTION CONFIGURATION
# ============================================================

OUTPUT_SCORES = (
    ROOT_DIR / "scores" / "scores_superlim.jsonl"
)

SCORE_THRESHOLD = 0.5


# ============================================================
# 4. TRAINING AND EVALUATION CONFIGURATION
# ============================================================

BETA = 1
