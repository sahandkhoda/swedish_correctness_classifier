"""Configuration specific to the SuperLim dataset."""

from utils.directories import ROOT_DIR, DATA_DIR

DATA_DIR = DATA_DIR / "dalaj-ged-superlim"
TRAIN_FILE = DATA_DIR / "dalaj-ged-superlim_train.jsonl"
DEV_FILE = DATA_DIR / "dalaj-ged-superlim_dev.jsonl"
TEST_FILE = DATA_DIR / "dalaj-ged-superlim_test.jsonl"

MODEL = ROOT_DIR / "svr_dir" / "svr_superlim.joblib"
OUTPUT_SCORES = ROOT_DIR / "scores_dir" / "scores_superlim.jsonl"
SCORE_THRESHOLD = 0.5
BETA = 1.0

# Auxiliary features are generated using out-of-fold predictions.
AUXILIARY_FOLDS = 5
MIN_ERROR_LABEL_COUNT = 25
ERROR_LABEL_RANDOM_STATE = 42
