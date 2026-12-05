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
                 SCALA VALIDATION
=======================================================

SPEARMAN    : 0.5662
ROC_AUC     : 0.8267
MAE         : 0.3268
RMSE        : 0.4118

=======================================================
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path    # file and directory path handling
import numpy as np          # numerical operations and array handling
import pandas as pd         # data manipulation and Parquet file reading
import joblib               # save and load trained models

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

from predict_scala import ( # load ModernBERT and extract embeddings
    load_encoder,           # load the ModernBERT tokenizer and encoder
    embed                   # extract embeddings for a list of sentences
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Download the ScaLa dataset (Swedish) from: 
#   https://huggingface.co/datasets/alexandrainst/scala/tree/main/sv

# Resolve paths relative to this script rather than the
# directory from which Python happens to be executed.
ROOT_DIR = Path(__file__).resolve().parent

# Data directory.
DATA_DIR = ROOT_DIR / "data" / "scala"

# ScaLA provides separate training and validation Parquet files.
TRAIN_FILE = DATA_DIR / "train-00000-of-00001.parquet"
VALIDATION_FILE = DATA_DIR / "val-00000-of-00001.parquet"

# Fallback training file if the regular training file is absent.
FULL_TRAIN_FILE = ROOT_DIR / "data" / "scala" / "full_train-00000-of-00001.parquet"

# Save the trained regression pipeline.
OUTPUT_FILE = ROOT_DIR / "svr.joblib_scala"

# Reproducibility.
SEED = 42

# The proportion of the dataset to use for validation.
# OBS! Used only if no official validation file is available.
VALIDATION_SIZE = 0.2       # 20% of the data is used for validation

# SVR regularization parameter.
# A higher value means less regularization, 
# allowing the model to fit the training data more closely.
SVR_C = 1.0

# Embedding extraction configuration.
# Balances processing speed and memory usage.
# Improves GPU utilization by processing multiple sentences simultaneously.
BATCH_SIZE = 16

# Binary classification threshold for ROC-AUC evaluation.
SCORE_THRESHOLD = 0.5

# These are the fields required to train the model.
# corruption_type is intentionally NOT required because
# it is nullable and is not used as a model input.
REQUIRED_FIELDS = ("text", "label")

# Dataset labels mapped to numerical grammaticality scores.
    #   correct sentence   ==> label=correct   ==> 1.0.
    #   incorrect sentence ==> label=incorrect ==> 0.0.
# This is a binary scoring approach because the dataset does 
# not provide continuous grammaticality scores.
LABEL_TO_SCORE = {
    "incorrect": 0.0,
    "correct": 1.0
}

# ============================================================
# 3. REPRODUCIBILITY
# ============================================================

# Set a fixed random seed to make experiments reproducible.
set_seed(SEED)


# ============================================================
# 4. LOAD AND VALIDATE SCALA DATA
# ============================================================

def load_data(path):
    """
    Load and validate a ScaLA Parquet file.

    Expected dataset fields:
        text             : Swedish sentence
        label            : correct / incorrect
        corruption_type  : null / flip_neighbours / delete

    The corruption_type field is optional because it can
    legitimately contain null values.

    Returns:
        A list of dictionaries containing:
            text
            label
            score
            corruption_type
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    print(f"\nLoading dataset: {path.name}")


    # ----------------------------------------------------
    # Read the Parquet file into a pandas DataFrame.
    # ----------------------------------------------------
    try:
        dataframe = pd.read_parquet(path)
   
    except ImportError as error:
        raise ImportError(
            "A Parquet engine is required to read ScaLA.\n"
            "Install one using:\n"
            "   pip install pyarrow"
        ) from error

    except Exception as error:
        raise RuntimeError(
            f"Could not read dataset file: {path}"
        ) from error


    # ----------------------------------------------------
    # Validate each row (example) in the DataFrame.
    # ----------------------------------------------------

    rows = []

    # Track corruption types for dataset analysis.
    corruption_counts = {}

    # Iterate through the dataset and validate each example.
    for index, row in dataframe.iterrows():

        row_number = index + 1

        # ----------------------------------------------------
        # Validate required fields
        # ----------------------------------------------------

        missing_fields = [
            field
            for field in REQUIRED_FIELDS
            if field not in row
        ]

        if missing_fields:
            raise ValueError(
                f"Missing required ScaLA fields: {missing_fields} "
                f"at line {row_number}.\n"
                f"Available fields: {list(row)}"
            )


        # ----------------------------------------------------
        # Validate sentence
        # ----------------------------------------------------

        sentence = row["text"]

        if not isinstance(sentence, str) or not sentence.strip():
            raise ValueError(
                f"Invalid or empty sentence at row {row_number}."
            )

        # Remove leading and trailing whitespaces.
        sentence = sentence.strip()


        # ----------------------------------------------------
        # Validate grammaticality label
        # ----------------------------------------------------

        label = row["label"]

        if not isinstance(label, str):
            raise ValueError(
                f"Invalid label at row {row_number}: {label}"
            )

        # Remove leading and trailing whitespaces.
        # Convert to lowercase for consistency.
        label = label.strip().lower()

        # Check that the label is one of the expected values.
        if label not in LABEL_TO_SCORE:
            raise ValueError(
                f"Unknown label '{label}' at row {row_number}."
            )

        # Convert the categorical label into a numerical score.
        score = LABEL_TO_SCORE[label]


        # ----------------------------------------------------
        # Read corruption metadata
        # ----------------------------------------------------

        # Correct sentences can have a null corruption type.
        # Missing values are therefore expected and valid.
        corruption_type = row.get("corruption_type", None)

        # Handle missing or empty corruption_type values.
        if pd.isna(corruption_type):
            corruption_type = None

        elif isinstance(corruption_type, str):
            # Remove leading and trailing whitespaces.
            corruption_type = corruption_type.strip()

            # If it is empty after stripping, set it to None.
            if not corruption_type:
                corruption_type = None
        else:
            raise ValueError(
                f"Invalid corruption_type at row {row_number}."
            )

        # Missing values are recorded as 'None'.
        corruption_array = (
            corruption_type
            if corruption_type is not None
            else "None"
        )

        # Count corruption types for analysis.
        corruption_counts[corruption_array] = (
            corruption_counts.get(corruption_array, 0) + 1
        )

        
        # ------------------------------------------------
        # Store normalized representation
        # ------------------------------------------------

        rows.append({
            "text": sentence,
            "label": label,
            "score": score,
            "corruption_type": corruption_type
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

    print("\nCorruption type distribution:")

    for corruption, count in sorted(corruption_counts.items()):
        percentage = count / len(rows) * 100

        print(
            f"  {corruption}: {count} "
            f"({percentage:.2f}%)"
        )

    return rows


# ============================================================
# 5. SPLIT TRAINING AND VALIDATION DATA
# ============================================================

def split_data(train_rows, valid_rows=None):
    """
    Prepare training and validation datasets.

    If an official validation dataset is available, use it
    directly rather than randomly splitting the training data.

    Otherwise, create an internal stratified split based on
    the correct/incorrect labels.

    Corruption metadata is not used as an input feature.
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
# 6. LOAD PRETRAINED MODERNBERT
# ============================================================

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


# ============================================================
# 7. EXTRACT TEXT EMBEDDINGS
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
# 8. EVALUATE MODEL PERFORMANCE
# ============================================================

def evaluate_model(regressor, X, y):
    """
    Evaluate the regression model.

    Metrics:
        Spearman: Ranking correlation between predicted
                  and reference grammaticality scores.

        ROC-AUC:  Ability to distinguish correct and
                  incorrect sentences.

        MAE:      Mean absolute prediction error.

        RMSE:     Root mean squared prediction error.
    """

    # Predict grammaticality scores.
    predictions = regressor.predict(X)

    # Keep predictions within the required [0, 1] range.
    predictions = np.clip(
        predictions,
        0.0,
        1.0
    )

    # --------------------------------------------------------
    # Spearman correlation
    # --------------------------------------------------------

    spearman = spearmanr(
        y,
        predictions
    ).statistic

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    # Convert the reference scores into binary labels.
    binary_targets = y >= SCORE_THRESHOLD

    # ROC-AUC requires both classes to be present.
    if len(np.unique(binary_targets)) == 2:

        auc = roc_auc_score(
            binary_targets,
            predictions
        )

    else:
        auc = float("nan")

    # --------------------------------------------------------
    # Regression metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y,
            predictions
        )
    )

    return {
        "spearman": spearman,
        "roc_auc": auc,
        "mae": mae,
        "rmse": rmse
    }


# ============================================================
# 9. TRAIN THE SVR MODEL
# ============================================================

def train():

    # --------------------------------------------------------
    # Load ScaLA training data
    # --------------------------------------------------------

    if TRAIN_FILE.exists():

        train_rows = load_data(TRAIN_FILE)

    elif FULL_TRAIN_FILE.exists():

        print(
            "\nStandard training file not found. "
            "Using full_train instead."
        )

        train_rows = load_data(FULL_TRAIN_FILE)

    else:

        raise FileNotFoundError(
            "No ScaLA training file was found. "
            "Check the ScaLa directory and dataset paths."
        )

    # --------------------------------------------------------
    # Load official validation data if available
    # --------------------------------------------------------

    if VALIDATION_FILE.exists():

        valid_rows = load_data(VALIDATION_FILE)

    else:

        valid_rows = None

    # Prepare the training and validation datasets.
    train_rows, valid_rows = split_data(
        train_rows,
        valid_rows
    )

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

    print("\nValidation results:")
    print("-" * 40)

    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name}: {value:.4f}")

        else:
            print(
                f"{name}: Not available "
                "(only one class in validation data)"
            )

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
# 10. RUN TRAINING
# ============================================================

if __name__ == "__main__":
    train()
