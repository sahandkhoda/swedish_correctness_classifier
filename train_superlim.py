"""
Train a Swedish grammaticality scoring model using Dalaj-GED-SuperLim.

The model predicts a continuous score between 0 and 1:

    0 = grammatically incorrect
    1 = grammatically correct

The original dataset contains binary grammaticality labels:
    "incorrect" -> 0.0
    "correct"   -> 1.0

The training pipeline consists of two components:

1. ModernBERT:
   Converts Swedish sentences into numerical embeddings.

2. Support Vector Regression (SVR):
   Learns to predict grammaticality scores from those embeddings.

ModernBERT is used as a feature extractor. Its pretrained weights
are not fine-tuned during SVR training.

The trained regression pipeline is saved as svr_superlim.joblib.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path    # file and directory path handling
import numpy as np          # numerical operations and array handling
import joblib               # save and load trained models
import json                 # load and parse JSON data

from scipy.stats import spearmanr   # spearman rank correlation evaluation

from sklearn.model_selection import train_test_split    # split data into training and validation sets
from sklearn.pipeline import make_pipeline              # create a machine learning pipeline
from sklearn.preprocessing import StandardScaler        # standardize features
from sklearn.svm import SVR                             # support vector regression model
from sklearn.metrics import (   # metrics for model evaluation
    mean_absolute_error,        # mean absolute error
    mean_squared_error,         # mean squared error
    roc_auc_score               # roc area under the curve
)

from transformers import set_seed   # random seed for reproducibility

from predict import (   # load ModernBERT and extract embeddings
    load_encoder,       # load the ModernBERT tokenizer and encoder
    embed               # extract embeddings for a list of sentences
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# The training dataset is a JSONL file where each line is a JSON object
# representing a single training example. Each example contains:
# - "text": The Swedish sentence to evaluate.
# - "score": A continuous score between 0 and 1 indicating grammaticality.
# - "label": A categorical label ("good" or "poor") for the sentence.
# - "group": A group identifier to prevent data leakage.
#
# Download the ScaLa dataset (Swedish) from: 
#   https://sprakbanken.se/en/resources/dalaj-ged-superlim?.com

# Resolve paths relative to this script rather than the
# directory from which Python happens to be executed.
ROOT_DIR = Path(__file__).resolve().parent

# ScaLA provides separate training and validation Parquet files.
TRAIN_FILE = ROOT_DIR / "data" / "dalaj-ged-superlim" / "dalaj-ged-superlim_train.jsonl"
VALIDATION_FILE = ROOT_DIR / "data" / "dalaj-ged-superlim" / "dalaj-ged-superlim_val.jsonl"

# Fallback training file if the regular training file is absent.
FULL_TRAIN_FILE = ROOT_DIR / "data" / "dalaj-ged-superlim" / "dalaj-ged-superlim_full_train.jsonl"

# Save the trained regression pipeline.
OUTPUT_FILE = ROOT_DIR / "svr.joblib_superlim"

# Reproducibility.
SEED = 42

# The proportion of the dataset to use for validation.
# OBS! Used only if no official validation file is available.
VALIDATION_SIZE = 0.2       # 20% of the data is used for validation

# SVR regularization parameter.
# A higher value means less regularization, 
# allowing the model to fit the training data more closely.
SVR_C = 1.0

# Binary classification threshold for ROC-AUC evaluation.
SCORE_THRESHOLD = 0.5


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

# Set a fixed random seed to make experiments reproducible.
set_seed(SEED)


# ============================================================
# 4. LOAD AND VALIDATE TRAINING DATA
# ============================================================

def load_data(path):
    """Load and validate the Dalaj-GED-SuperLim JSONL dataset."""

    # Dataset labels mapped to numerical grammaticality scores.
        #   correct sentence   ==> label=correct   ==> 1.0.
        #   incorrect sentence ==> label=incorrect ==> 0.0.
    # This is a binary scoring approach because the dataset does 
    # not provide continuous grammaticality scores.
    LABEL_TO_SCORE = {
        "incorrect": 0.0,
        "correct": 1.0
    }


    # Each line in the JSONL file represents one training example.
    rows = []


    # Open the file and read it line by line to avoid loading the entire
    # dataset into memory at once, which is important for large datasets.
    with open(path, encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            # Skip empty lines.
            if not line.strip():
                continue

            # Load the JSON data and handle any parsing errors gracefully.
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from error


            # Check that all required fields are present.
            required_fields = ("sentence", "label")

            if not all(field in row for field in required_fields):
                raise ValueError(
                    f"Missing required field on line {line_number}."
                )
            

            # Validate the sentence.
            sentence = row["sentence"]

            # Make sure the sentence contains valid text.
            if not isinstance(sentence, str) or not sentence.strip():
                raise ValueError(
                    f"Invalid sentence on line {line_number}."
                )

            # Validate the categorical label.
            label = row["label"]

            if label not in LABEL_TO_SCORE:
                raise ValueError(
                    f"Invalid label '{label}' on line {line_number}."
                )


            # Convert the categorical label into a numerical score.
            score = LABEL_TO_SCORE[label]


            # Store the data using the field names expected
            # by the remaining training pipeline.
            rows.append({
                "text": sentence.strip(),
                "label": label,
                "score": score
            })

    # Ensure that the dataset contains enough examples.
    if len(rows) < 10:
        raise ValueError("At least 10 labelled examples are required.")

    print(f"Loaded {len(rows)} training examples.")
    print(f"Correct: {sum(row['label'] == 'correct' for row in rows)}")
    print(f"Incorrect: {sum(row['label'] == 'incorrect' for row in rows)}")

    return rows


# ============================================================
# 5. SPLIT TRAINING AND VALIDATION DATA
# ============================================================

def split_data(rows):
    """
    Split the dataset into training and validation sets.

    Stratification preserves the approximate proportion
    of correct and incorrect sentences in both sets.
    """

    # Extract the categorical labels for stratification.
    labels = [row["label"] for row in rows]

    # Split the examples while preserving label distribution.
    train_rows, valid_rows = train_test_split(
        rows,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=labels
    )

    print(f"Training examples: {len(train_rows)}")
    print(f"Validation examples: {len(valid_rows)}")

    return train_rows, valid_rows


# ============================================================
# 6. LOAD PRETRAINED MODERNBERT
# ============================================================

# Load the pretrained ModernBERT tokenizer and encoder.
#
# The tokenizer converts sentences into tokens, while the encoder
# processes them and generates contextual representations.
#
# ModernBERT is used only for feature extraction. Its weights
# remain unchanged during the SVR training process.

tok, model = load_encoder()


# ============================================================
# 7. EXTRACT TEXT EMBEDDINGS
# ============================================================

def extract_embeddings(rows, tokenizer, encoder):
    """Convert sentences into numerical embeddings."""

    # Extract the sentences from the dataset.
    texts = [row["text"] for row in rows]

    # The embed function handles tokenization, model inference
    # and pooling to produce one fixed-size vector per sentence.
    return embed(texts, tokenizer, encoder)


# ============================================================
# 8. EVALUATE MODEL PERFORMANCE
# ============================================================

def evaluate_model(model, X, y):
    """Calculate regression and ranking performance metrics."""

    # Generate predicted grammaticality scores.
    predictions = model.predict(X)

    # Keep predictions within the required [0, 1] range.
    predictions = np.clip(predictions, 0, 1)

    # Spearman measures how well the model ranks sentences
    # compared with their reference grammaticality scores.
    correlation = spearmanr(y, predictions).statistic

    # Convert numerical targets into binary categories.
    # The dataset uses 0.0 for incorrect and 1.0 for correct.
    binary_targets = y >= SCORE_THRESHOLD

    # ROC-AUC requires examples from both classes.
    if len(np.unique(binary_targets)) == 2:
        auc = roc_auc_score(binary_targets, predictions)
    else:
        auc = float("nan")

    # Calculate the average absolute prediction error.
    mae = mean_absolute_error(y, predictions)

    # Calculate the square root of the mean squared error.
    rmse = np.sqrt(mean_squared_error(y, predictions))

    return {
        "spearman": correlation,
        "roc_auc": auc,
        "mae": mae,
        "rmse": rmse
    }


# ============================================================
# 9. TRAIN THE SVR MODEL
# ============================================================

def train():

    # Load and validate the complete dataset.
    rows = load_data(TRAIN_FILE)

    # Separate the examples into training and validation sets.
    train_rows, valid_rows = split_data(rows)

    # Extract embeddings separately for each split.
    #
    # This ensures that validation examples are not used when
    # fitting the SVR model or its feature scaler.
    print("\nExtracting training embeddings...")

    X_train = extract_embeddings(train_rows, tok, model)

    print("Extracting validation embeddings...")

    X_valid = extract_embeddings(valid_rows, tok, model)

    # Extract the corresponding target grammaticality scores.
    y_train = np.array([row["score"] for row in train_rows])
    y_valid = np.array([row["score"] for row in valid_rows])

    print(f"\nEmbedding shape: {X_train.shape}")

    # Build a regression pipeline consisting of:
    #
    # 1. StandardScaler:
    #    Standardizes embedding features before regression.
    #
    # 2. SVR:
    #    Learns the relationship between embeddings and
    #    grammaticality scores.
    #
    # Keeping both steps in one pipeline ensures that the same
    # preprocessing is applied during training and prediction.
    regressor = make_pipeline(
        StandardScaler(),
        SVR(C=SVR_C)
    )

    # Train the regression model using training embeddings only.
    regressor.fit(X_train, y_train)

    # Evaluate performance on previously unseen validation groups.
    metrics = evaluate_model(regressor, X_valid, y_valid)

    # Display the validation results.
    print("\nValidation results:")

    for name, value in metrics.items():
        if np.isfinite(value):
            print(f"{name}: {value:.4f}")
        else:
            print(f"{name}: Not available (only one class in validation data)")

    # Save the complete pipeline, including the fitted scaler and SVR.
    # ModernBERT is loaded separately in predict.py.
    joblib.dump(regressor, OUTPUT_FILE)

    print(f"\nTrained on {len(train_rows)} examples.")
    print(f"Validated on {len(valid_rows)} examples.")
    print(f"Model saved to {OUTPUT_FILE}")


# ============================================================
# 10. RUN TRAINING
# ============================================================

if __name__ == "__main__":
    train()


"""
| Spearman | ROC-AUC | Time (s) | Samples/min |
|---|---|---|---|
| 0.584 | 0.814 | 22.3 | 323 |
"""