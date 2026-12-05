"""
Train a Swedish grammaticality scoring model.

The model predicts a continuous score between 0 and 1:
    0 = grammatically incorrect
    1 = grammatically correct

The training pipeline consists of two components:

1.  ModernBERT:
    Converts Swedish text into numerical embeddings.

2.  Support Vector Regression (SVR):
    Learns to predict grammaticality scores from those embeddings.

ModernBERT is used as a feature extractor. Its pretrained weights
are not fine-tuned during SVR training.

The trained regression pipeline is saved as svr_baseline.joblib.
"""

"""
| Spearman | ROC-AUC | Time (s) | Samples/min |
|---|---|---|---|
| 0.528 | 0.783 | 22.3 | 323 |
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import json
import joblib
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from transformers import set_seed
from predict_dir.predict_baseline import (
    load_encoder,
    embed
)


# ============================================================
# 2. SET RANDOM SEED
# ============================================================

# Set a fixed seed to make the training process reproducible.
#
# This controls random operations in Python, NumPy and PyTorch.
# Using the same seed helps ensure that repeated experiments
# start from the same random state.
#
# This is important when comparing different model configurations,
# because we want differences in results to come from our changes
# rather than random variation.

SEED = 0
set_seed(SEED)  # seeds python, numpy and torch


# ============================================================
# 3. LOAD TRAINING DATA
# ============================================================

# The training dataset is stored in JSONL format.
# Each line represents one training example.
#
# Every example contains:
#   id     : Unique identifier for the example.
#   text   : Swedish sentence or text.
#   score  : Target grammaticality score between 0 and 1.
#   label  : Binary category (good or poor).
#   error  : Description of grammatical errors, if applicable.
#   group  : Identifier connecting an original text to its
#            corrupted version.
#
# We load all training examples into a list of dictionaries.
#
# Only the text and score fields are used for model training.
# The other fields provide additional information about the data.

rows = [json.loads(line) for line in open("data/train.jsonl", encoding="utf-8")]

def load_data(path):
    """Load and validate the labelled JSONL training dataset."""

    rows = []

    with open(path, encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            row = json.loads(line)

            required_fields = ("text", "score", "label", "group")

            if not all(field in row for field in required_fields):
                raise ValueError(
                    f"Missing required field on line {line_number}."
                )

            if not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(
                    f"Invalid text on line {line_number}."
                )

            try:
                row["score"] = float(row["score"])
            except (TypeError, ValueError):
                raise ValueError(
                    f"Invalid score on line {line_number}."
                )

            if not np.isfinite(row["score"]) or not 0 <= row["score"] <= 1:
                raise ValueError(
                    f"Score must be between 0 and 1 on line {line_number}."
                )

            if row["label"] not in ("good", "poor"):
                raise ValueError(
                    f"Invalid label on line {line_number}."
                )

            rows.append(row)

    if len(rows) < 10:
        raise ValueError("At least 10 labelled examples are required.")

    if len({row["group"] for row in rows}) < 2:
        raise ValueError("At least two different source groups are required.")

    return rows



# ============================================================
# 4. LOAD PRETRAINED MODERNBERT
# ============================================================

# Load the pretrained ModernBERT tokenizer and encoder.
#
# The tokenizer converts text into tokens that the transformer
# can process.
#
# The encoder processes these tokens and generates contextual
# representations (hidden states).
#
# We use the pretrained model as a feature extractor rather
# than fine-tuning its weights during this training process.

tok, model = load_encoder()


# ============================================================
# 5. EXTRACT TEXT EMBEDDINGS
# ============================================================

# Convert every training text into a numerical representation.
#
# The embed() function:
#
# 1. Tokenizes the input texts.
# 2. Processes them in batches.
# 3. Passes the tokens through ModernBERT.
# 4. Extracts the final hidden states.
# 5. Applies mean pooling across the real tokens.
#
# Mean pooling produces one fixed-size vector per text.
#
# Padding tokens are excluded from the average using the
# attention mask.
#
# The resulting matrix X contains one embedding per example.
#
# Shape:
#   X = (number of examples, embedding dimension)

texts = [row["text"] for row in rows]
X = embed(texts, tok, model)


# ============================================================
# 6. PREPARE TARGET SCORES
# ============================================================

# Extract the grammaticality scores associated with each text.
#
# These scores are the target values that the SVR model should
# learn to predict.
#
# Each score is a continuous value between 0 and 1:
#
#   0.0 = Very poor grammatical correctness
#   1.0 = Very good grammatical correctness
#
# The order must correspond exactly to the embeddings in X.

y = np.array([row["score"] for row in rows])


# ============================================================
# 7. BUILD AND TRAIN THE REGRESSION MODEL
# ============================================================

# Create a machine learning pipeline consisting of:
#
# 1. StandardScaler:
#    Standardizes the embedding features so that they have
#    approximately zero mean and unit variance.
#
#    This is important because SVR is sensitive to feature
#    scales, and standardized features help its optimization.
#
# 2. SVR:
#    Support Vector Regression learns the relationship between
#    the text embeddings and their grammaticality scores.
#
#    C controls the regularization strength / penalty for
#    prediction errors.
#
# The pipeline ensures that the same preprocessing is applied
# whenever the model makes predictions.
#
# Calling fit() trains both the scaler and the SVR model.

regressor = make_pipeline(
    StandardScaler(),
    SVR(C=1.0)
)

regressor.fit(X, y)


# ============================================================
# 8. SAVE THE TRAINED MODEL
# ============================================================

# Save the complete regression pipeline to disk.
#
# This includes both:
#   - The fitted StandardScaler.
#   - The trained SVR model.
#
# During prediction, we can load this file without training
# the regression model again.
#
# ModernBERT is loaded separately in predict.py.

joblib.dump(regressor, "svr_baseline.joblib")


# ============================================================
# 9. TRAINING SUMMARY
# ============================================================

# Print a confirmation that training has finished.
# This also makes it easy to verify how many examples were used.

print(f"Trained on {len(rows)} examples and saved svr_baseline.joblib")