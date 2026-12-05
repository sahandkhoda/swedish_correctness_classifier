
"""
SWEDISH GRAMMATICALITY SCORING - SUPERLIM TRAINING

Training pipeline:

    1. Load the official SuperLim training JSONL file.
    2. Load the official SuperLim development JSONL file.
    3. Validate both dataset splits.
    4. Convert labels into numerical grammaticality scores.
    5. Load the shared ModernBERT encoder.
    6. Extract training sentence embeddings.
    7. Extract development sentence embeddings.
    8. Train a StandardScaler + SVR pipeline.
    9. Evaluate on the official development set.
    10. Save the trained regression pipeline.

ModernBERT is used as a frozen feature extractor.

Only StandardScaler and SVR are fitted.

The shared encoder, configuration and metrics utilities
are imported from utils.

SuperLim-specific configuration:
    FBETA = 1.0


=======================================================
           SUPERLIM VALIDATION RESULTS
=======================================================
SPEARMAN              : 0.6761
ROC_AUC               : 0.8903
MAE                   : 0.2779
RMSE                  : 0.3684
ACCURACY              : 0.8126
FBETA                 : 0.8118
KRIPPENDORFF_ALPHA    : 0.6242
=======================================================

"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import numpy as np
import joblib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from transformers import set_seed

from config.common_config import (
    BATCH_SIZE,
    SVR_C,
    SEED
)

from config.superlim_config import (
    TRAIN_FILE,
    DEV_FILE,
    MODEL,
    BETA,
    SCORE_THRESHOLD
)

# SuperLim-specific data loader.
from utils.data_loader.superlim_loader import (
    superlim_loader
)

# Shared ModernBERT functionality.
from utils.encoder import (
    load_encoder,
    embed
)

# Shared evaluation metrics.
from utils.calculate_metrics import (
    calculate_metrics
)


# ============================================================
# 2. VALIDATE OFFICIAL DATASET SPLITS
# ============================================================

def validate_splits(
    train_rows,
    dev_rows
):
    """
    Validate the official SuperLim training and development splits.

    The official development set is used directly.

    No random splitting is performed.

    Both datasets must contain correct and incorrect examples.
    """

    # --------------------------------------------------------
    # Validate dataset sizes
    # --------------------------------------------------------

    if len(train_rows) < 10:

        raise ValueError(
            "The SuperLim training dataset contains "
            "too few examples."
        )

    if len(dev_rows) < 2:

        raise ValueError(
            "The SuperLim development dataset contains "
            "too few examples."
        )

    # --------------------------------------------------------
    # Validate class distributions
    # --------------------------------------------------------

    for split_name, rows in (

        ("training", train_rows),

        ("development", dev_rows)

    ):

        unique_labels = {
            row["label"]
            for row in rows
        }

        # Both classes are required for meaningful
        # binary classification evaluation.
        if len(unique_labels) < 2:

            raise ValueError(
                f"The {split_name} dataset must contain "
                "both correct and incorrect examples."
            )

    # --------------------------------------------------------
    # Display split information
    # --------------------------------------------------------

    print(
        "\nOfficial SuperLim dataset splits:"
    )

    print(
        f"Training:    {len(train_rows)}"
    )

    print(
        f"Development: {len(dev_rows)}"
    )


# ============================================================
# 3. EXTRACT TEXT EMBEDDINGS
# ============================================================

def extract_embeddings(
    rows,
    tokenizer,
    encoder,
    batch_size=BATCH_SIZE
):
    """
    Convert SuperLim sentences into ModernBERT embeddings.

    Only the sentence text is passed to ModernBERT.

    Labels and metadata are excluded.

    This uses the shared embed() implementation from
    utils.encoder rather than duplicating embedding logic.
    """

    # The loader already standardized 'sentence' into 'text'.
    texts = [row["text"] for row in rows]

    return embed(
        texts,
        tokenizer,
        encoder,
        batch_size
    )


# ============================================================
# 4. EVALUATE TRAINED MODEL
# ============================================================

def evaluate_model(
    regressor,
    X,
    y
):
    """
    Evaluate the trained regression model.

    1. Generate continuous grammaticality predictions.
    2. Calculate all seven evaluation metrics.
    3. Return the metrics dictionary.

    Uses the shared metrics implementation.
    """

    # Generate predictions on the development embeddings.
    predictions = regressor.predict(
        X
    )

    # Calculate metrics using SuperLim's beta value.
    metrics = calculate_metrics(
        predictions,
        y,
        score_threshold=SCORE_THRESHOLD,
        beta=BETA
    )

    return metrics


# ============================================================
# 5. TRAIN THE SVR MODEL
# ============================================================

def train():

    # --------------------------------------------------------
    # Set random seed
    # --------------------------------------------------------

    # Ensure reproducibility of the training workflow.
    set_seed(SEED)

    # --------------------------------------------------------
    # Load official training dataset
    # --------------------------------------------------------

    print("\nLoading SuperLim training dataset...")

    train_rows = superlim_loader(
        TRAIN_FILE
    )

    # --------------------------------------------------------
    # Load official development dataset
    # --------------------------------------------------------

    print("\nLoading SuperLim development dataset...")

    dev_rows = superlim_loader(
        DEV_FILE
    )

    # --------------------------------------------------------
    # Validate dataset splits
    # --------------------------------------------------------

    validate_splits(
        train_rows,
        dev_rows
    )

    # --------------------------------------------------------
    # Load pretrained ModernBERT
    # --------------------------------------------------------

    print("\nLoading pretrained ModernBERT...")

    # The same shared encoder is used by ScaLA.
    tokenizer, encoder = load_encoder()

    # --------------------------------------------------------
    # Extract training embeddings
    # --------------------------------------------------------

    print("\nExtracting training embeddings...")

    X_train = extract_embeddings(
        train_rows,
        tokenizer,
        encoder
    )

    # --------------------------------------------------------
    # Extract development embeddings
    # --------------------------------------------------------

    print("\nExtracting development embeddings...")

    X_dev = extract_embeddings(
        dev_rows,
        tokenizer,
        encoder
    )

    # --------------------------------------------------------
    # Prepare numerical targets
    # --------------------------------------------------------

    # Convert the categorical labels into numerical scores.
    #
    # correct   -> 1.0
    # incorrect -> 0.0

    y_train = np.array([row["score"] for row in train_rows], dtype=np.float32)
    y_dev = np.array([row["score"] for row in dev_rows], dtype=np.float32)

    print(f"\nTraining embedding shape: {X_train.shape}")
    print(f"Development embedding shape: {X_dev.shape}")

    # --------------------------------------------------------
    # Build regression pipeline
    # --------------------------------------------------------

    # StandardScaler:
    # Standardizes the ModernBERT embedding features.
    #
    # SVR:
    # Learns the relationship between embeddings and
    # grammaticality scores.
    #
    # The complete pipeline is saved so that prediction
    # uses the same preprocessing as training.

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

    print("\nTraining SuperLim SVR...")

    regressor.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Evaluate on official development set
    # --------------------------------------------------------

    print("\nEvaluating model on development set...")

    metrics = evaluate_model(
        regressor,
        X_dev,
        y_dev
    )

    # --------------------------------------------------------
    # Display validation results
    # --------------------------------------------------------

    print("\n" + "=" * 55)
    print("             SUPERLIM VALIDATION RESULTS")
    print("=" * 55)
    print(f"\nF-beta beta: {BETA}")

    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name.upper():<25}: {value:.4f}")

        else:
            print(f"{name.upper():<25}: Not available")

    print("=" * 55)

    # --------------------------------------------------------
    # Save trained model
    # --------------------------------------------------------

    # Create the output directory if necessary.
    MODEL.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save StandardScaler and SVR together.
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
    print(f"Development examples: {len(dev_rows)}")
    print(f"Model saved to: {MODEL}")
    print("\nFinal model:")
    print("ModernBERT embeddings -> StandardScaler -> SVR")


# ============================================================
# 6. RUN TRAINING
# ============================================================

if __name__ == "__main__":

    train()
