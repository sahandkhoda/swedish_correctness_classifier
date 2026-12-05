"""
SWEDISH GRAMMATICALITY SCORING - SCALA TRAINING

Training pipeline:

    1. Load the ScaLA Swedish dataset.
    2. Validate text, labels and corruption metadata.
    3. Convert grammaticality labels into numerical scores.
    4. Split the data into training and validation sets.
    5. Load the pretrained ModernBERT encoder.
    6. Extract sentence embeddings.
    7. Train an SVR regression model.
    8. Evaluate the model.
    9. Save the trained pipeline.

ModernBERT is used as a frozen feature extractor.

Only StandardScaler and SVR are fitted.

Corruption type is retained for dataset analysis,
but is NOT provided to the model as an input feature.


=======================================================
             VALIDATION RESULTS
=======================================================
SPEARMAN              : 0.5662
ROC_AUC               : 0.8267
MAE                   : 0.3268
RMSE                  : 0.4118
ACCURACY              : 0.7344
FBETA                 : 0.7280
KRIPPENDORFF_ALPHA    : 0.4695
=======================================================

Training completed.
----------------------------------------
Training examples: 1024
Validation examples: 256

=======================================================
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

# Dataset-specific loader.
from utils.data_loader.scala_loader import scala_loader

# Shared ModernBERT functionality.
from utils.encoder import (
    load_encoder,
    embed
)

# Shared evaluation metrics.
from utils.calculate_metrics import calculate_metrics


# ============================================================
# 2. SPLIT TRAINING AND VALIDATION DATA
# ============================================================

def split_data(
    train_rows,
    valid_rows=None
):
    """
    Prepare training and validation datasets.

    If an official validation dataset is available,
    use it directly.

    Otherwise, create an internal stratified split
    based on the correct/incorrect labels.

    Corruption metadata is NOT used as an input feature.

    Returns:
        train_rows:
            Training examples.

        valid_rows:
            Validation examples.
    """

    # --------------------------------------------------------
    # Use official validation data when available
    # --------------------------------------------------------

    if valid_rows is not None:

        print(
            "\nUsing the official ScaLA validation split."
        )

        print(
            f"Training examples: {len(train_rows)}"
        )

        print(
            f"Validation examples: {len(valid_rows)}"
        )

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
    class_counts = pd.Series(
        labels
    ).value_counts()

    # Stratification requires enough examples from
    # each class to create both subsets.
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

    print(
        f"Training examples: {len(train_rows)}"
    )

    print(
        f"Validation examples: {len(valid_rows)}"
    )

    return train_rows, valid_rows


# ============================================================
# 3. TRAIN THE SVR MODEL
# ============================================================

def train():

    # --------------------------------------------------------
    # Set random seed
    # --------------------------------------------------------

    # Ensure reproducibility of the training workflow.
    set_seed(SEED)

    # --------------------------------------------------------
    # Load training dataset
    # --------------------------------------------------------

    if TRAIN_FILE.exists():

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
            "Check the directory and dataset paths."
        )

    # --------------------------------------------------------
    # Load official validation dataset if available
    # --------------------------------------------------------

    if VALIDATION_FILE.exists():
        valid_rows = scala_loader(VALIDATION_FILE)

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

    print("\nLoading pretrained ModernBERT...")

    tokenizer, encoder = load_encoder()

    # --------------------------------------------------------
    # Extract training embeddings
    # --------------------------------------------------------

    print("\nExtracting training embeddings...")

    # Only sentence text is passed to ModernBERT.
    # Labels and corruption metadata are excluded.
    train_texts = [row["text"] for row in train_rows]

    X_train = embed(
        train_texts,
        tokenizer,
        encoder
    )

    # --------------------------------------------------------
    # Extract validation embeddings
    # --------------------------------------------------------

    print("\nExtracting validation embeddings...")

    valid_texts = [row["text"] for row in valid_rows]

    X_valid = embed(
        valid_texts,
        tokenizer,
        encoder
    )

    # --------------------------------------------------------
    # Prepare numerical targets
    # --------------------------------------------------------

    # Convert the grammaticality labels into numerical scores.
    y_train = np.array([row["score"] for row in train_rows], dtype=np.float32)
    y_valid = np.array([row["score"] for row in valid_rows], dtype=np.float32)

    print(f"\nTraining embedding shape: {X_train.shape}")
    print(f"Validation embedding shape: {X_valid.shape}")

    # --------------------------------------------------------
    # Build regression pipeline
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
    # Evaluate the model on validation data
    # --------------------------------------------------------

    print("\nEvaluating model...")

    # Generate continuous grammaticality predictions.
    predictions = regressor.predict(
        X_valid
    )

    # Calculate all evaluation metrics.
    # The same function is also used during final evaluation.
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
    # Save trained model
    # --------------------------------------------------------

    # Ensure that the output directory exists.
    MODEL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save the complete StandardScaler + SVR pipeline.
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
