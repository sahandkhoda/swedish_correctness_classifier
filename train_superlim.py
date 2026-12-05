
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

from pathlib import Path    # file and directory path handling
import numpy as np          # numerical operations and array handling
import json                 # for json files handling
import joblib               # save and load trained models

from scipy.stats import spearmanr   # spearman rank correlation evaluation

from sklearn.pipeline import make_pipeline              # create a machine learning pipeline
from sklearn.preprocessing import StandardScaler        # standardize features
from sklearn.svm import SVR                             # support vector regression model
from sklearn.metrics import (   # metrics for model evaluation
    mean_absolute_error,        # mean absolute error
    mean_squared_error,         # mean squared error
    roc_auc_score,              # roc area under the curve
    accuracy_score,             # accuracy
    fbeta_score,                # fbeta
)

from transformers import set_seed   # random seed for reproducibility

from predict_superlim import (  # load ModernBERT and extract embeddings
    load_encoder,               # load the ModernBERT tokenizer and encoder
    embed                       # extract embeddings for a list of sentences
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Download the Superlim dataset (Swedish) from: 
#   https://sprakbanken.se/en/resources/dalaj-ged-superlim?.com

# Resolve paths relative to this script rather than the
# directory from which Python happens to be executed.
ROOT_DIR = Path(__file__).resolve().parent

# Data directory.
DATA_DIR = ROOT_DIR / "data" / "dalaj-ged-superlim"

# SuperLim provides separate training and development JSON files.
# No splitting of data needed.
TRAIN_FILE = DATA_DIR / "dalaj-ged-superlim_train.jsonl"
DEV_FILE = DATA_DIR / "dalaj-ged-superlim_dev.jsonl"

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
# 4. LOAD AND VALIDATE SUPERLIM DATA
# ============================================================

def load_data(path):
    """
    Load and validate a Dalaj-GED-SuperLim JSONL file.

    Expected fields:
        sentence  : Swedish sentence
        label     : correct / incorrect
        meta      : optional annotation metadata

    Metadata is retained for analysis but is not
    used as a model input.

    Returns:
        List of dictionaries containing:
            text
            label
            score
            meta
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    print(f"\nLoading dataset: {path.name}")


    # ----------------------------------------------------
    # Validate each row (example) in the JSON.
    # ----------------------------------------------------

    rows = []

    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            # Remove leading and trailing whitespaces.
            if not line.strip():
                continue

            
            try:
                row = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number} "
                    f"in {path.name}."
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object at line {line_number}."
                )

            
            # ------------------------------------------------
            # Validate required fields
            # ------------------------------------------------

            missing_fields = [
                field
                for field in REQUIRED_FIELDS
                if field not in row
            ]

            if missing_fields:
                raise ValueError(
                    f"Missing required SuperLim fields: {missing_fields} "
                    f"at line {line_number}.\n"
                    f"Available fields: {list(row.keys())}"
                )

            
            # ------------------------------------------------
            # Validate sentence
            # ------------------------------------------------
            
            sentence = row.get("sentence")

            if not isinstance(sentence, str) or not sentence.strip():
                raise ValueError(
                    f"Missing or invalid sentence at line {line_number}."
                )

            # Remove leading and trailing whitespaces.
            sentence = sentence.strip()


            # ------------------------------------------------
            # Validate grammaticality label
            # ------------------------------------------------

            label = row.get("label")

            if not isinstance(label, str):
                raise ValueError(
                    f"Invalid label at line {line_number}."
                )

            # Remove leading and trailing whitespaces.
            # Convert to lowercase for consistency.
            label = label.strip().lower()

            # Check that the label is one of the expected values.
            if label not in LABEL_TO_SCORE:
                raise ValueError(
                    f"Unknown label '{label}' at line {line_number}."
                )

            score = LABEL_TO_SCORE[label]

            # ------------------------------------------------
            # Read metadata
            # ------------------------------------------------

            # Metadata is optional for the model.
            # It contains error annotations and learner information.
            meta = row.get("meta", {})

            if meta is None:
                meta = {}

            if not isinstance(meta, dict):
                raise ValueError(
                    f"Invalid metadata at line {line_number}."
                )

            # ------------------------------------------------
            # Store normalized representation
            # ------------------------------------------------

            rows.append({
                "text": sentence,
                "label": label,
                "score": score,
                "meta": meta,
            })

    # Check whether there are records.
    if not rows:
        raise ValueError(
            f"No valid examples found in {path}."
        )

    # Ensure that the dataset contains enough examples.
    if len(rows) < 10:
        raise ValueError(
            f"Only {len(rows)} valid examples were found. "
            "At least 10 examples are required."
        )


    # --------------------------------------------------------
    # Dataset statistics
    # --------------------------------------------------------

    correct_count = sum(
        row["label"] == "correct"
        for row in rows
    )

    incorrect_count = sum(
        row["label"] == "incorrect"
        for row in rows
    )

    print(f"Loaded examples: {len(rows)}")
    print(f"Correct: {correct_count}")
    print(f"Incorrect: {incorrect_count}")

    return rows


# ============================================================
# 5. VALIDATE TRAINING AND DEVELOPMENT SPLITS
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
# 6. EXTRACT TEXT EMBEDDINGS
# ============================================================

def extract_embeddings(rows, tokenizer, encoder):
    """
    Convert sentences into numerical embeddings.

    Only the sentence text is passed to ModernBERT.

    Neither the label nor meta is included.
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
# 7. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(y_true, predictions):
    """
    Calculate regression, ranking and classification metrics.

    The reference labels are binary:
        0 = incorrect
        1 = correct
    """

    y_true = np.asarray(y_true, dtype=float)

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    predictions = np.clip(
        predictions,
        0.0,
        1.0
    )

    # Convert regression scores into binary predictions.
    predicted_labels = (
        predictions >= SCORE_THRESHOLD
    ).astype(int)

    reference_labels = y_true.astype(int)

    # --------------------------------------------------------
    # Ranking metrics
    # --------------------------------------------------------

    spearman = spearmanr(
        y_true,
        predictions
    ).statistic

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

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
    # Classification metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        reference_labels,
        predicted_labels
    )

    f05 = fbeta_score(
        reference_labels,
        predicted_labels,
        beta=0.5,
        zero_division=0,
    )

    # Nominal Krippendorff's Alpha for two sets of
    # categorical annotations: reference and prediction.
    alpha = calculate_krippendorff_alpha(
        reference_labels,
        predicted_labels
    )

    return {
        "spearman": spearman,
        "roc_auc": auc,
        "mae": mae,
        "rmse": rmse,
        "accuracy": accuracy,
        "f0.5": f05,
        "krippendorff_alpha": alpha,
    }


# ============================================================
# 8. KRIPPENDORFF'S ALPHA
# ============================================================

def calculate_krippendorff_alpha(reference, predicted):
    """
    Calculate nominal Krippendorff's Alpha for two
    categorical annotations per example.

    This implementation does not require an additional package.
    """

    reference = np.asarray(reference, dtype=int)
    predicted = np.asarray(predicted, dtype=int)

    if len(reference) != len(predicted):
        raise ValueError(
            "Reference and prediction lengths do not match."
        )

    n = len(reference)

    if n < 2:
        return float("nan")

    # Observed disagreement between the two annotations.
    observed_disagreement = np.mean(
        reference != predicted
    )

    # Pool both sets of annotations.
    combined = np.concatenate([
        reference,
        predicted
    ])

    categories, counts = np.unique(
        combined,
        return_counts=True
    )

    total = len(combined)

    # Expected disagreement by chance.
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
# 9. TRAIN SVR MODEL
# ============================================================

def train():

    # --------------------------------------------------------
    # Load official datasets
    # --------------------------------------------------------

    train_rows = load_data(TRAIN_FILE)

    dev_rows = load_data(DEV_FILE)

    validate_splits(
        train_rows,
        dev_rows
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

    X_train = extract_embeddings(
        train_rows,
        tokenizer,
        encoder
    )

    y_train = np.array([
        row["score"]
        for row in train_rows
    ], dtype=np.float32)

    # --------------------------------------------------------
    # Extract development embeddings
    # --------------------------------------------------------

    print("\nExtracting development embeddings...")

    X_dev = extract_embeddings(
        dev_rows,
        tokenizer,
        encoder
    )

    y_dev = np.array([
        row["score"]
        for row in dev_rows
    ], dtype=np.float32)

    print(f"\nTraining embedding shape: {X_train.shape}")
    print(f"Development embedding shape: {X_dev.shape}")

    # --------------------------------------------------------
    # Create regression pipeline
    # --------------------------------------------------------

    # StandardScaler normalizes embedding dimensions.
    # SVR learns to predict grammaticality scores.
    #
    # Both components are saved together to ensure
    # identical preprocessing during prediction.

    regressor = make_pipeline(
        StandardScaler(),
        SVR(
            C=SVR_C,
            kernel="rbf",
        )
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    print("\nTraining SVR...")

    regressor.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # Validate
    # --------------------------------------------------------

    print("\nEvaluating on the official development set...")

    dev_predictions = regressor.predict(X_dev)

    metrics = calculate_metrics(
        y_dev,
        dev_predictions
    )

    print("\n" + "=" * 55)
    print("           SUPERLIM VALIDATION RESULTS")
    print("=" * 55)

    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name.upper():<22}: {value:.4f}")
        else:
            print(f"{name.upper():<22}: Not available")

    print("=" * 55)

    # --------------------------------------------------------
    # Save complete pipeline
    # --------------------------------------------------------

    joblib.dump(
        regressor,
        OUTPUT_FILE
    )

    print(f"\nTraining examples: {len(train_rows)}")
    print(f"Development examples: {len(dev_rows)}")
    print(f"Model saved to: {OUTPUT_FILE}")


# ============================================================
# 10. RUN TRAINING
# ============================================================

if __name__ == "__main__":
    train()
