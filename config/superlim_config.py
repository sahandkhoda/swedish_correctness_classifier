"""
SUPERLIM CONFIGURATION

Contains all settings specific to the SuperLim dataset.
"""

from utils.directories import ROOT_DIR, DATA_DIR


# ============================================================
# 1. DATASET PATHS
# ============================================================

# Root directory containing the official SuperLim dataset.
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

# A prediction >= 0.5 is classified as grammatically correct.
SCORE_THRESHOLD = 0.5


# ============================================================
# 4. TRAINING CONFIGURATION
# ============================================================

# Beta = 1 corresponds to the F1-score.
BETA = 1.0


# ============================================================
# 5. AUXILIARY FEATURE CONFIGURATION
# ============================================================

# Number of folds used to generate out-of-fold predictions.
# Each training example receives auxiliary features from
# models that were not trained on that particular example.
AUXILIARY_FOLDS = 5


# Error categories with fewer examples than this threshold
# are grouped into a shared "__OTHER_ERROR__" category.
# This prevents extremely rare categories from making
# stratified cross-validation unstable.
MIN_ERROR_LABEL_COUNT = 25


# Random seed for auxiliary models and cross-validation.
ERROR_LABEL_RANDOM_STATE = 42