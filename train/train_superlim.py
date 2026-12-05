
"""
Swedish Grammaticality Scoring - Dalaj-GED-SuperLim

Training pipeline:
    1. Load the official SuperLim training and development JSONL files.
    2. Validate sentences, labels and metadata.
    3. Convert labels into numerical grammaticality scores.
    4. Extract sentence embeddings using ModernBERT.
    5. Train an SVR regression model.
    6. Evaluate on the official development set.
    7. Save the complete regression pipeline.

The ModernBERT encoder is used as a frozen feature extractor.
Only StandardScaler and SVR are fitted.

=======================================================
           SUPERLIM VALIDATION RESULTS
=======================================================
SPEARMAN              : 0.6761
ROC_AUC               : 0.8903
MAE                   : 0.2779
RMSE                  : 0.3684
ACCURACY              : 0.8126
F0.5                  : 0.8118
KRIPPENDORFF_ALPHA    : 0.6242
=======================================================

"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import numpy as np          # numerical operations and array handling
import joblib               # save and load trained models

from sklearn.pipeline import make_pipeline              # create a machine learning pipeline
from sklearn.preprocessing import StandardScaler        # standardize features
from sklearn.svm import SVR                             # support vector regression model

from transformers import set_seed   # random seed for reproducibility

from utils.data_loader.superlim_loader import superlim_loader
from utils.calculate_metrics import calculate_metrics
from utils.directories import (
    ROOT_DIR,               # root directory
    DATA_DIR                # data directory
)

from predict.predict_superlim import (  # load ModernBERT and extract embeddings
    load_encoder,               # load the ModernBERT tokenizer and encoder
    embed                       # extract embeddings for a list of sentences
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Download the Superlim dataset (Swedish) from: 
#   https://sprakbanken.se/en/resources/dalaj-ged-superlim?.com

# SuperLim provides separate training and development JSON files.
# No splitting of data needed.
TRAIN_FILE = DATA_DIR / "dalaj-ged-superlim" / "dalaj-ged-superlim_train.jsonl"
DEV_FILE = DATA_DIR / "dalaj-ged-superlim" / "dalaj-ged-superlim_dev.jsonl"

# Save the trained regression pipeline.
OUTPUT_FILE = ROOT_DIR / "svr.joblib_superlim"

# Reproducibility.
SEED = 42

# SVR regularization parameter.
# A higher value means less regularization, 
# allowing the model to fit the training data more closely.
SVR_C = 1.0

# Embedding extraction configuration
# Balances processing speed and memory usage.
# Improves GPU utilization by processing multiple sentences simultaneously.
BATCH_SIZE = 16

# Binary classification threshold for ROC-AUC evaluation.
SCORE_THRESHOLD = 0.5

# These are the fields required to train the model.
# meta is intentionally NOT required because
# it is nullable and is not used as a model input.
REQUIRED_FIELDS = ("sentence", "label")

# SuperLim label mapping.
LABEL_TO_SCORE = {
    "incorrect": 0.0,
    "correct": 1.0,
}


# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

set_seed(SEED)


# ============================================================
# 4. VALIDATE TRAINING AND DEVELOPMENT SPLITS
# ============================================================

def validate_splits(train_rows, dev_rows):
    """
    Validate the official training and development splits.

    The official development set is used directly.
    We do not randomly split the training data.

    SuperLim does not provide a stable example ID or
    group identifier in the supplied JSONL records.
    """

    if len(train_rows) < 10:
        raise ValueError(
            "The training dataset contains too few examples."
        )

    if len(dev_rows) < 2:
        raise ValueError(
            "The development dataset contains too few examples."
        )

    for split_name, rows in (
        ("training", train_rows),
        ("development", dev_rows),
    ):

        unique_labels = {
            row["label"] for row in rows
        }

        if len(unique_labels) < 2:
            raise ValueError(
                f"The {split_name} dataset must contain "
                "both correct and incorrect examples."
            )

    print("\nOfficial dataset splits:")
    print(f"Training:    {len(train_rows)}")
    print(f"Development: {len(dev_rows)}")


# ============================================================
# 5. EXTRACT TEXT EMBEDDINGS
# ============================================================

def extract_embeddings(rows, tokenizer, encoder):
    """
    Convert sentences into numerical embeddings.

    Only the sentence text is passed to ModernBERT.

    Neither the label nor metadata is included.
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
# 6. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, predictions):
    """
    Calculate all evaluation metrics.

    Ranking metrics:
        Spearman:
            Ranking correlation between predicted and
            reference grammaticality scores.

        ROC-AUC:
            Ability to distinguish correct and incorrect
            sentences.

    Regression metrics:
        MAE:
            Mean absolute prediction error.

        RMSE:
            Root mean squared prediction error.

    Classification and agreement metrics:
        Accuracy:
            Percentage of correctly classified sentences.

        F0.5:
            F-beta score with beta=0.5, giving more weight
            to precision than recall.

        Krippendorff's Alpha:
            Agreement between reference and predicted labels.
    """

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )


    if len(y_true) != len(predictions):
        raise ValueError(
            "Reference and prediction lengths do not match."
        )

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    if not np.all(np.isfinite(y_true)):
        raise ValueError("Reference scores contain invalid values.")

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Predictions contain invalid values.")


    # Keep predicted grammaticality scores within [0, 1].
    predictions = np.clip(
        predictions,
        0.0,
        1.0
    )


    # Convert scores into binary labels.
    reference_labels = (
        y_true >= SCORE_THRESHOLD
    ).astype(int)

    predicted_labels = (
        predictions >= SCORE_THRESHOLD
    ).astype(int)


    # --------------------------------------------------------
    # Rankning metrics
    # --------------------------------------------------------

    spearman = spearmanr(
        y_true,
        predictions
    ).statistic

    if len(np.unique(reference_labels)) == 2:

        auc = roc_auc_score(
            reference_labels,
            predictions
        )

    else:
        auc = float("nan")

    # --------------------------------------------------------
    # Regression metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            predictions
        )
    )

    # --------------------------------------------------------
    # Classification and agreement metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        reference_labels,
        predicted_labels
    )

    f05 = fbeta_score(
        reference_labels,
        predicted_labels,
        beta=0.5,
        zero_division=0
    )

    alpha = calculate_krippendorff_alpha(
        reference_labels,
        predicted_labels
    )

    # --------------------------------------------------------
    # All metrics
    # --------------------------------------------------------
    return {
        "spearman": spearman,
        "roc_auc": auc,
        "mae": mae,
        "rmse": rmse,
        "accuracy": accuracy,
        "f0.5": f05,
        "krippendorff_alpha": alpha
    }


# ============================================================
# 7. KRIPPENDORFF'S ALPHA
# ============================================================

def calculate_krippendorff_alpha(reference, predicted):
    """
    Calculate nominal Krippendorff's Alpha.

    Measures the agreement between reference labels
    and predicted labels.

    Both inputs must contain categorical binary labels.
    """

    reference = np.asarray(reference, dtype=int)
    predicted = np.asarray(predicted, dtype=int)

    if len(reference) != len(predicted):
        raise ValueError(
            "Reference and prediction lengths do not match."
        )

    if len(reference) < 2:
        return float("nan")

    # --------------------------------------------------------
    # Observed disagreement
    # --------------------------------------------------------

    observed_disagreement = np.mean(
        reference != predicted
    )

    # --------------------------------------------------------
    # Pool both sets of annotations
    # --------------------------------------------------------

    combined = np.concatenate([
        reference,
        predicted
    ])

    categories, counts = np.unique(
        combined,
        return_counts=True
    )

    total = len(combined)

    # --------------------------------------------------------
    # Expected disagreement by chance
    # --------------------------------------------------------

    expected_disagreement = sum(
        count * (total - count)
        for count in counts
    ) / (total * (total - 1))

    if expected_disagreement == 0:
        return float("nan")

    return (
        1.0 -
        observed_disagreement / expected_disagreement
    )


# ============================================================
# 8. EVALUATE TRAINED MODEL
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
        predictions
    )

    return metrics


# ============================================================
# 9. TRAIN THE SVR MODEL
# ============================================================

def train():

    # --------------------------------------------------------
    # Load training datasets
    # --------------------------------------------------------

    if TRAIN_FILE.exists() and DEV_FILE.exists():
        
        train_rows = superlim_loader(TRAIN_FILE)
        dev_rows = superlim_loader(DEV_FILE)
        
        validate_splits(
            train_rows,
            dev_rows
        )

    else:

        raise FileNotFoundError(
            "No training or development files were found. "
            "Check the directory and dataset paths."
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
    # Extract development embeddings
    # --------------------------------------------------------

    print("\nExtracting development embeddings...")

    X_dev = extract_embeddings(
        dev_rows,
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

    y_dev = np.array(
        [row["score"] for row in dev_rows], 
        dtype=np.float32
    )

    print(f"\nTraining embedding shape: {X_train.shape}")
    print(f"Development embedding shape: {X_dev.shape}")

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

    print("\nTraining SVR...")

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
        X_dev,
        y_dev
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
    # Save the trained regression pipeline
    # --------------------------------------------------------

    joblib.dump(
        regressor,
        OUTPUT_FILE
    )
    print("\nTraining completed.")
    print("-" * 40)
    
    print(f"\nTraining examples: {len(train_rows)}")
    print(f"Development examples: {len(dev_rows)}")
    
    print(f"Model saved to: {OUTPUT_FILE}")

    print("\nFinal model:")
    print("ModernBERT embeddings -> StandardScaler -> SVR")


# ============================================================
# 10. RUN TRAINING
# ============================================================

if __name__ == "__main__":
    train()
