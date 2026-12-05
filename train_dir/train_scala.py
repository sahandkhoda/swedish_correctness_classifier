
"""
SWEDISH GRAMMATICALITY SCORING - SCALA TRAINING

Training pipeline:

    1. Load ScaLA training data.
    2. Load official validation data if available.
    3. Otherwise, create an internal validation split.
    4. Extract ModernBERT sentence embeddings.
    5. Train StandardScaler + SVR.
    6. Calculate validation metrics.
    7. Save the trained pipeline.

ModernBERT is used as a frozen feature extractor.
Only StandardScaler and SVR are trained.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from transformers import set_seed

from config.common_config import (
    BATCH_SIZE,
    SVR_C, 
    SEED
)

from config.scala_config import (
    TRAIN_FILE,
    VALIDATION_FILE,
    FULL_TRAIN_FILE,
    MODEL,
    VALIDATION_SIZE,
    BETA,
    SCORE_THRESHOLD
)

from utils.data_loader.scala_loader import scala_loader

from utils.encoder import (
    load_encoder,
    embed
)

from utils.calculate_metrics import calculate_metrics


# ============================================================
# 2. SPLIT TRAINING AND VALIDATION DATA
# ============================================================

def split_data(train_rows, valid_rows=None):
    """
    Prepare training and validation datasets.

    Use the official validation split when available.
    Otherwise, create an internal stratified split.
    """

    if valid_rows is not None:

        print("\nUsing the official ScaLA validation split.")
        print(f"Training examples: {len(train_rows)}")
        print(f"Validation examples: {len(valid_rows)}")

        return train_rows, valid_rows

    print(
        "\nNo official validation file found. "
        "Creating an internal validation split."
    )

    labels = [row["label"] for row in train_rows]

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
# 3. TRAIN THE SVR MODEL
# ============================================================

def train():

    # --------------------------------------------------------
    # Set random seed
    # --------------------------------------------------------

    set_seed(SEED)

    # --------------------------------------------------------
    # Load training dataset
    # --------------------------------------------------------

    if TRAIN_FILE.exists():

        print(f"\nLoading training data: {TRAIN_FILE}")

        train_rows = scala_loader(TRAIN_FILE)

    elif FULL_TRAIN_FILE.exists():

        print(
            "\nStandard training file not found. "
            "Using full_train instead."
        )

        train_rows = scala_loader(FULL_TRAIN_FILE)

    else:

        raise FileNotFoundError(
            "No ScaLA training file was found. "
            "Check the dataset paths in scala_config.py."
        )

    # --------------------------------------------------------
    # Load validation dataset
    # --------------------------------------------------------

    if VALIDATION_FILE.exists():

        print(f"\nLoading validation data: {VALIDATION_FILE}")

        valid_rows = scala_loader(VALIDATION_FILE)

    else:

        valid_rows = None

    train_rows, valid_rows = split_data(
        train_rows,
        valid_rows
    )

    # --------------------------------------------------------
    # Load ModernBERT
    # --------------------------------------------------------

    print("\nLoading pretrained ModernBERT...")

    tokenizer, encoder = load_encoder()

    # --------------------------------------------------------
    # Extract training embeddings
    # --------------------------------------------------------

    print("\nExtracting training embeddings...")

    train_texts = [
        row["text"] for row in train_rows
    ]

    X_train = embed(
        train_texts,
        tokenizer,
        encoder,
        batch_size=BATCH_SIZE
    )

    # --------------------------------------------------------
    # Extract validation embeddings
    # --------------------------------------------------------

    print("\nExtracting validation embeddings...")

    valid_texts = [
        row["text"] for row in valid_rows
    ]

    X_valid = embed(
        valid_texts,
        tokenizer,
        encoder,
        batch_size=BATCH_SIZE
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
    # Build regression pipeline
    # --------------------------------------------------------

    regressor = make_pipeline(
        StandardScaler(),
        SVR(
            C=SVR_C,
            kernel="rbf"
        )
    )

    # --------------------------------------------------------
    # Train model
    # --------------------------------------------------------

    print("\nTraining SVR model...")

    regressor.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Evaluate model
    # --------------------------------------------------------

    print("\nEvaluating model...")

    predictions = regressor.predict(X_valid)

    metrics = calculate_metrics(
        predictions,
        y_valid,
        score_threshold=SCORE_THRESHOLD,
        beta=BETA
    )

    # --------------------------------------------------------
    # Display validation results
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print("             VALIDATION RESULTS")
    print("=" * 55)

    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name.upper():<25}: {value:.4f}")

        else:
            print(f"{name.upper():<25}: Not available")

    print("=" * 55)

    # --------------------------------------------------------
    # Save model
    # --------------------------------------------------------

    MODEL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        regressor,
        MODEL
    )

    # --------------------------------------------------------
    # Training summary
    # --------------------------------------------------------

    print("\nTraining completed.")
    print("-" * 40)
    print(f"Training examples: {len(train_rows)}")
    print(f"Validation examples: {len(valid_rows)}")
    print(f"Model saved to: {MODEL}")
    print("\nFinal model:")
    print("ModernBERT embeddings -> StandardScaler -> SVR")


# ============================================================
# 4. RUN TRAINING
# ============================================================

if __name__ == "__main__":

    train()
