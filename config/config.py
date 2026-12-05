"""
SHARED CONFIGURATION

Contains parameters used across the ScaLA training,
prediction and evaluation pipelines.

Keeping these values in one location ensures that
all three workflows use consistent settings.
"""

import torch

from utils.directories import ROOT_DIR, DATA_DIR


# ============================================================
# 1. MODERNBERT CONFIGURATION
# ============================================================

# Pretrained Swedish-compatible ModernBERT encoder.
MODEL_NAME = "AI-Sweden-Models/ModernBERT-large"

# Maximum number of tokens per sentence.
MAX_LENGTH = 128

# Number of sentences processed simultaneously.
BATCH_SIZE = 16

# Select GPU when available, otherwise use CPU.
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 2. GRAMMATICALITY SCORE CONFIGURATION
# ============================================================

# Minimum and maximum allowed prediction scores.
MIN_SCORE = 0.0
MAX_SCORE = 1.0

# Threshold for converting continuous scores into labels.
# Score >= 0.5: Correct
# Score < 0.5: Incorrect
SCORE_THRESHOLD = 0.5


# ============================================================
# 3. TRAINING CONFIGURATION
# ============================================================

# SVR regularization parameter.
SVR_C = 1.0

# Beta parameter for the F-beta evaluation metric.
BETA = 1.0

# Random seed for reproducibility.
SEED = 42

# Validation proportion used when no official
# validation dataset is available.
VALIDATION_SIZE = 0.2


# ============================================================
# 4. DATASET PATHS
# ============================================================

SCALA_DATA_DIR = DATA_DIR / "scala"

TRAIN_FILE = (
    SCALA_DATA_DIR / "train-00000-of-00001.parquet"
)

VALIDATION_FILE = (
    SCALA_DATA_DIR / "val-00000-of-00001.parquet"
)

FULL_TRAIN_FILE = (
    SCALA_DATA_DIR / "full_train-00000-of-00001.parquet"
)

TEST_FILE = (
    SCALA_DATA_DIR / "test-00000-of-00001.parquet"
)


# ============================================================
# 5. MODEL OUTPUT PATH
# ============================================================

OUTPUT_MODEL = (
    ROOT_DIR / "svr" / "svr_scala.joblib"
)


# ============================================================
# 6. DEFAULT PREDICTION OUTPUT
# ============================================================

OUTPUT_SCORES = (
    ROOT_DIR / "scores" / "scores_scala.jsonl"
)


# ============================================================
# 7. SUPERLIM CONFIGURATION
# ============================================================

# Official Dalaj-GED-SuperLim dataset directory.
SUPERLIM_DATA_DIR = (
    DATA_DIR / "dalaj-ged-superlim"
)

# Official training split.
SUPERLIM_TRAIN_FILE = (
    SUPERLIM_DATA_DIR / "dalaj-ged-superlim_train.jsonl"
)

# Official development split.
SUPERLIM_DEV_FILE = (
    SUPERLIM_DATA_DIR / "dalaj-ged-superlim_dev.jsonl"
)

# Official test split.
SUPERLIM_TEST_FILE = (
    SUPERLIM_DATA_DIR / "dalaj-ged-superlim_test.jsonl"
)


# ============================================================
# 8. SUPERLIM MODEL CONFIGURATION
# ============================================================

# Keep SuperLim's original model filename.
SUPERLIM_MODEL = (
    ROOT_DIR / "svr" / "svr_superlim.joblib"
)


# ============================================================
# 9. SUPERLIM EVALUATION CONFIGURATION
# ============================================================

# SuperLim uses beta=0.5.
#
# This gives precision more weight than recall.
#
# This is intentionally different from ScaLA's beta=1.0.
SUPERLIM_BETA = 0.5

# Use the same binary classification threshold.
SUPERLIM_SCORE_THRESHOLD = 0.5

# SuperLim prediction output.
SUPERLIM_OUTPUT_SCORES = (
    ROOT_DIR / "scores" / "scores_superlim.jsonl"
)
