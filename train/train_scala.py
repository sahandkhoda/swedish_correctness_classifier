"""
Swedish Grammaticality Scoring - ScaLA Training

Training pipeline:
    1. Load the ScaLA Swedish dataset from Parquet files.
    2. Validate text, labels and corruption metadata.
    3. Convert grammaticality labels into numerical scores.
    4. Split the data into training and validation sets.
    5. Extract sentence embeddings using ModernBERT.
    6. Train an SVR regression model.
    7. Evaluate the model and save the trained pipeline.

The ModernBERT encoder is used as a frozen feature extractor.
Only StandardScaler and SVR are fitted.

Corruption type is retained for dataset analysis, but is NOT
provided to the model as an input feature. At prediction time,
the corruption type of an unseen sentence is unknown.


=======================================================
             VALIDATION RESULTS
=======================================================
SPEARMAN              : 0.5662
ROC_AUC               : 0.8267
MAE                   : 0.3268
RMSE                  : 0.4118
ACCURACY              : 0.7344
F0.5                  : 0.7386
KRIPPENDORFF_ALPHA    : 0.4695
=======================================================

Training completed.
----------------------------------------
Training examples: 1024
Validation examples: 256
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import numpy as np          # numerical operations and array handling
import pandas as pd         # data manipulation and Parquet file reading
import joblib               # save and load trained models

from sklearn.model_selection import train_test_split    # split data into training and validation sets
from sklearn.pipeline import make_pipeline              # create a machine learning pipeline
from sklearn.preprocessing import StandardScaler        # standardize features
from sklearn.svm import SVR                             # support vector regression model


from transformers import set_seed   # random seed for reproducibility

from utils.data_loader.data_loader import load_data_scala
from utils.metrics import calculate_metrics
from utils.directories import (
    ROOT_DIR,               # root directory
    DATA_DIR                # data directory
)

from predict.predict_scala import (
    load_encoder,           # load the ModernBERT tokenizer and encoder
    embed,                  # extract embeddings for a list of sentences

    BATCH_SIZE,             # embedding extraction configuration
    SCORE_THRESHOLD,        # binary classification threshold for ROC-AUC evaluation
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Download the ScaLa dataset (Swedish) from: 
#   https://huggingface.co/datasets/alexandrainst/scala/tree/main/sv

# ScaLA provides separate training and validation Parquet files.
TRAIN_FILE = DATA_DIR / "scala" / "train-00000-of-00001.parquet"
VALIDATION_FILE = DATA_DIR / "scala" / "val-00000-of-00001.parquet"

# Fallback training file if the regular training file is absent.
FULL_TRAIN_FILE = DATA_DIR / "scala" / "full_train-00000-of-00001.parquet"

# Save the trained regression pipeline.
OUTPUT_FILE = ROOT_DIR / "svr" / "svr.joblib_scala"

# The proportion of the dataset to use for validation.
# OBS! Used only if no official validation file is available.
VALIDATION_SIZE = 0.2       # 20% of the data is used for validation

# SVR regularization parameter.
# A higher value means less regularization, 
# allowing the model to fit the training data more closely.
SVR_C = 1.0


# F-beta configuration.
# beta=1.0 gives equal importance to precision and recall.
BETA = 0.5

# Reproducibility.
SEED = 42
set_seed(SEED)


# ============================================================
# 4. SPLIT TRAINING AND VALIDATION DATA
# ============================================================

def split_data(train_rows, valid_rows=None):
    """
    Prepare training and validation datasets.

    If an official validation dataset is available, use it
    directly rather than randomly splitting the training data; 
    otherwise, create an internal stratified split based on
    the correct/incorrect labels.

    Corruption metadata is NOT used as an input feature.
    """

    # --------------------------------------------------------
    # Use official validation data when available
    # --------------------------------------------------------

    if valid_rows is not None:

        print("\nUsing the official ScaLA validation split.")

        print(f"Training examples: {len(train_rows)}")
        print(f"Validation examples: {len(valid_rows)}")

        return train_rows, valid_rows

    # --------------------------------------------------------
    # Otherwise, create an internal validation split
    # --------------------------------------------------------

    print(
        "\nNo official validation file found. "
        "Creating an internal validation split."
    )

    labels = [
        row["label"]
        for row in train_rows
    ]

    # Stratification preserves the class distribution.
    # It requires enough examples from each class.
    class_counts = pd.Series(labels).value_counts()

    can_stratify = (
        len(class_counts) == 2
        and class_counts.min() >= 2
    )

    train_rows, valid_rows = train_test_split(
        train_rows,
        test_size=VALIDATION_SIZE,
        random_state=SEED,
        stratify=labels if can_stratify else None
    )

    print(f"Training examples: {len(train_rows)}")
    print(f"Validation examples: {len(valid_rows)}")

    return train_rows, valid_rows



# ============================================================
# 5. EXTRACT TEXT EMBEDDINGS
# ============================================================

def extract_embeddings(rows, tokenizer, encoder):
    """
    Convert sentences into numerical embeddings.

    Only the sentence text is passed to ModernBERT.

    Neither the label nor corruption_type is included.
    This ensures that the model learns from the language
    itself rather than relying on dataset metadata.
    """

    texts = [row["text"] for row in rows]

    return embed(
        texts,
        tokenizer,
        encoder,
        BATCH_SIZE
    )


# ============================================================
# 7. EVALUATE TRAINED MODEL
# ============================================================

def evaluate_model(regressor, X, y):
    """
    Evaluate a trained regression model.

    1. Generate predictions.
    2. Calculate all evaluation metrics.
    3. Return the metrics dictionary.
    """

    # Predict grammaticality scores.
    predictions = regressor.predict(X)

    # Calculate all evaluation metrics.
    metrics = calculate_metrics(
        y,
        predictions,
        score_threshold=SCORE_THRESHOLD,
        beta=BETA
    )

    return metrics


# ============================================================
# 8. TRAIN THE SVR MODEL
# ============================================================

def train():

    # --------------------------------------------------------
    # Load training datasets.
    # --------------------------------------------------------

    if TRAIN_FILE.exists():

        train_rows = load_data_scala(TRAIN_FILE)

    elif FULL_TRAIN_FILE.exists():

        print(
            "\nStandard training file not found. "
            "Using full_train instead."
        )

        train_rows = load_data_scala(FULL_TRAIN_FILE)

    else:

        raise FileNotFoundError(
            "No ScaLA training file was found. "
            "Check the directory and dataset paths."
        )

    # --------------------------------------------------------
    # Load official validation data if available
    # --------------------------------------------------------

    if VALIDATION_FILE.exists():
        valid_rows = load_data_scala(VALIDATION_FILE)

    else:
        valid_rows = None

    # Prepare the training and validation datasets.
    train_rows, valid_rows = split_data(
        train_rows,
        valid_rows
    )

    # --------------------------------------------------------
    # Load pretrained ModernBERT
    # --------------------------------------------------------

    # ModernBERT is used as a frozen feature extractor.
    #
    # The tokenizer converts Swedish sentences into tokens.
    # The encoder generates contextual representations.
    #
    # The encoder weights are not updated during training.
    #
    # Keeping the encoder frozen makes training considerably
    # faster and preserves the existing prediction pipeline.

    print("\nLoading pretrained ModernBERT...")

    tok, model = load_encoder()

    # --------------------------------------------------------
    # Extract training embeddings
    # --------------------------------------------------------

    print("\nExtracting training embeddings...")

    X_train = extract_embeddings(
        train_rows,
        tok,
        model
    )

    # --------------------------------------------------------
    # Extract validation embeddings
    # --------------------------------------------------------

    print("\nExtracting validation embeddings...")

    X_valid = extract_embeddings(
        valid_rows,
        tok,
        model
    )

    # --------------------------------------------------------
    # Prepare numerical targets
    # --------------------------------------------------------

    y_train = np.array(
        [row["score"] for row in train_rows],
        dtype=np.float32
    )

    y_valid = np.array(
        [row["score"] for row in valid_rows],
        dtype=np.float32
    )

    print(f"\nTraining embedding shape: {X_train.shape}")
    print(f"Validation embedding shape: {X_valid.shape}")

    # --------------------------------------------------------
    # Build the regression pipeline
    # --------------------------------------------------------

    # StandardScaler:
    # Standardizes the embedding features.
    #
    # SVR:
    # Learns the relationship between sentence embeddings
    # and grammaticality scores.
    #
    # Both components are saved together so prediction
    # uses exactly the same preprocessing as training.

    regressor = make_pipeline(
        StandardScaler(),
        SVR(
            C=SVR_C,
            kernel="rbf"
        )
    )

    # --------------------------------------------------------
    # Train the model
    # --------------------------------------------------------

    print("\nTraining SVR model...")

    regressor.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Evaluate the model
    # --------------------------------------------------------

    print("\nEvaluating model...")

    metrics = evaluate_model(
        regressor,
        X_valid,
        y_valid
    )
    print("\n" + "=" * 55)
    print("             VALIDATION RESULTS")
    print("=" * 55)

    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name.upper():<22}: {value:.4f}")

        else:
            print(f"{name.upper():<22}: Not available")

    print("=" * 55)

    # --------------------------------------------------------
    # Save the trained model
    # --------------------------------------------------------

    joblib.dump(
        regressor,
        OUTPUT_FILE
    )

    print("\nTraining completed.")
    print("-" * 40)

    print(f"Training examples: {len(train_rows)}")
    print(f"Validation examples: {len(valid_rows)}")

    print(f"Model saved to: {OUTPUT_FILE}")

    print("\nFinal model:")
    print("ModernBERT embeddings -> StandardScaler -> SVR")


# ============================================================
# 9. RUN TRAINING
# ============================================================

if __name__ == "__main__":
    train()
