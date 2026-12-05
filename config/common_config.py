"""
COMMON CONFIGURATION

Contains settings shared by the ScaLA and SuperLim
grammaticality scoring pipelines.
"""

import torch

from utils.directories import ROOT_DIR


# ============================================================
# 1. MODEL CONFIGURATION
# ============================================================

MODEL = (
    ROOT_DIR / "svr.joblib"
)


# ============================================================
# 2. MODERNBERT CONFIGURATION
# ============================================================

MODEL_NAME = "AI-Sweden-Models/ModernBERT-large"

MAX_LENGTH = 128

BATCH_SIZE = 16

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# 3. GRAMMATICALITY SCORE CONFIGURATION
# ============================================================

MIN_SCORE = 0.0

MAX_SCORE = 1.0


# ============================================================
# 4. SVR TRAINING CONFIGURATION
# ============================================================

SVR_C = 1.0

SEED = 42