"""
Swedish Grammaticality Evaluation - ScaLA

Evaluates a trained ScaLA model using the official test dataset.

Evaluation pipeline:
    1. Load the ScaLA test Parquet file.
    2. Validate the text and grammaticality labels.
    3. Convert labels into numerical reference scores.
    4. Create a temporary JSONL input file.
    5. Run predict_scala.py using the trained ScaLA model.
    6. Compare predictions with reference labels.
    7. Convert continuous scores into binary classifications.
    8. Calculate evaluation metrics.

Metrics:
    MAE:       Mean absolute error.
    MSE:       Mean squared error.
    ROC-AUC:   Ability to distinguish correct and incorrect sentences.
    Accuracy:  Classification accuracy.
    F-beta:    Weighted balance between precision and recall.
    Spearman:  Ranking correlation.
    RMSE:      Root mean squared error.

Prediction timing includes model loading and embedding extraction.


============================================================
                 SCALA EVALUATION
============================================================

Test examples: 2048
Model: svr.joblib_scala
Classification threshold: 0.5
F-beta beta: 1.0

Evaluation metrics:
---------------------------------------------
MEAN_ABSOLUTE_ERROR      : 0.3273
MEAN_SQUARED_ERROR       : 0.1741
ROC_AUC_SCORE            : 0.8197
ACCURACY_SCORE           : 0.7334
FBETA_SCORE              : 0.7331
SPEARMAN                 : 0.5541
RMSE                     : 0.4172

Classification distribution:
---------------------------------------------
Predicted correct:   1022
Predicted incorrect: 1026

Prediction performance:
---------------------------------------------
Total time:       632.42 seconds
Samples/minute:   194.30

============================================================
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import argparse
import json
import subprocess
import sys
import time
import tempfile

from pathlib import Path    # file and directory path handling
import numpy as np          # numerical operations and array handling
import pandas as pd         # data manipulation and Parquet file reading

from utils.directories import (
    ROOT_DIR,               # root directory
    DATA_DIR                # data directory
)

from utils.data_loader.scala_loader import scala_loader
from utils.calculate_metrics import calculate_metrics

from train.train_scala import (
    BETA,
)

from predict.predict_scala import(
    DEFAULT_MODEL,
    SCORE_THRESHOLD,
    MIN_SCORE,
    MAX_SCORE,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

DEFAULT_INPUT = DATA_DIR / "scala" / "test-00000-of-00001.parquet"

PREDICT_SCRIPT = ROOT_DIR / "predict_scala.py"


# ============================================================
# 3. LOAD AND VALIDATE TEST DATA
# ============================================================

def load_test_data(path):
    """
    Load and validate the ScaLA test dataset.

    Uses the existing scala_loader utility.

    Returns:
        List of validated dataset examples.
    """

    rows = scala_loader(path)

    print(f"\nTest examples: {len(rows)}")

    return rows


# ============================================================
# 4. RUN PREDICTIONS
# ============================================================

def run_predictions(rows, model_path, batch_size):
    """
    Generate predictions using predict_scala.py.

    Temporary JSONL files are used because the prediction
    function expects JSONL input.

    Returns:
        predictions: Dictionary mapping IDs to scores.
        elapsed: Total prediction time in seconds.
    """

    model_path = Path(model_path)

    # Resolve relative model paths from the project root.
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run train_scala.py before evaluation."
        )

    # --------------------------------------------------------
    # Create temporary input and output files
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        input_file = temp_dir / "test_input.jsonl"
        output_file = temp_dir / "test_predictions.jsonl"

        # ----------------------------------------------------
        # Prepare prediction input
        # ----------------------------------------------------

        with open(input_file, "w", encoding="utf-8") as file:

            for index, row in enumerate(rows):

                record = {
                    "id": str(index),
                    "text": row["text"]
                }

                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

        # ----------------------------------------------------
        # Generate predictions
        # ----------------------------------------------------

        print("\nRunning ScaLA predictions...")

        start_time = time.perf_counter()

        run_predictions(
            input_path=input_file,
            output_path=output_file,
            model_path=model_path,
            batch_size=batch_size
        )

        elapsed = time.perf_counter() - start_time

        # ----------------------------------------------------
        # Read predictions
        # ----------------------------------------------------

        if not output_file.is_file():
            raise RuntimeError(
                "Prediction function did not generate an output file."
            )

        predictions = {}

        with open(output_file, "r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                if not line.strip():
                    continue

                try:
                    record = json.loads(line)

                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid prediction JSON at line {line_number}."
                    ) from error

                if "id" not in record or "score" not in record:
                    raise ValueError(
                        f"Missing ID or score at line {line_number}."
                    )

                identifier = str(record["id"])

                try:
                    score = float(record["score"])

                except (TypeError, ValueError) as error:
                    raise ValueError(
                        f"Invalid prediction score for ID {identifier}."
                    ) from error

                if not np.isfinite(score):
                    raise ValueError(
                        f"Non-finite prediction for ID {identifier}."
                    )

                if not MIN_SCORE <= score <= MAX_SCORE:
                    raise ValueError(
                        f"Prediction outside [0, 1] for ID {identifier}."
                    )

                if identifier in predictions:
                    raise ValueError(
                        f"Duplicate prediction ID: {identifier}"
                    )

                predictions[identifier] = score

        return predictions, elapsed


# ============================================================
# 5. CALCULATE EVALUATION METRICS
# ============================================================

def evaluate_metrics(rows, predictions):
    """
    Calculate all evaluation metrics.

    Reuses utils.calculate_metrics rather than implementing
    the metrics separately.

    Returns:
        Dictionary containing all evaluation metrics.
    """

    # Reference grammaticality scores.
    y_true = np.array(
        [row["score"] for row in rows],
        dtype=float
    )

    # Retrieve predictions in the original dataset order.
    y_predicted = np.array(
        [
            predictions[str(index)]
            for index in range(len(rows))
        ],
        dtype=float
    )

    # Calculate all metrics using the shared utility.
    return calculate_metrics(
        y_predicted,
        y_true,
        SCORE_THRESHOLD,
        BETA
    )


# ============================================================
# 6. MAIN EVALUATION FUNCTION
# ============================================================

def evaluate(input_path, model_path, batch_size):
    """
    Complete ScaLA evaluation workflow.
    """

    # --------------------------------------------------------
    # Load test dataset
    # --------------------------------------------------------

    rows = load_test_data(input_path)

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    predictions, elapsed = run_predictions(
        rows,
        model_path,
        batch_size
    )

    # --------------------------------------------------------
    # Validate prediction IDs
    # --------------------------------------------------------

    expected_ids = {
        str(index)
        for index in range(len(rows))
    }

    predicted_ids = set(predictions.keys())

    if expected_ids != predicted_ids:

        missing = expected_ids - predicted_ids
        extra = predicted_ids - expected_ids

        raise ValueError(
            "Prediction IDs do not match test IDs.\n"
            f"Missing predictions: {len(missing)}\n"
            f"Unexpected predictions: {len(extra)}"
        )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    metrics = evaluate_metrics(
        rows,
        predictions
    )

    # --------------------------------------------------------
    # Classification distribution
    # --------------------------------------------------------

    predicted_scores = np.array(
        [
            predictions[str(index)]
            for index in range(len(rows))
        ],
        dtype=float
    )

    predicted_labels = (
        predicted_scores >= SCORE_THRESHOLD
    ).astype(int)

    # --------------------------------------------------------
    # Prediction performance
    # --------------------------------------------------------

    number_of_examples = len(rows)

    samples_per_minute = (
        number_of_examples / elapsed * 60
        if elapsed > 0
        else float("inf")
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("                 SCALA EVALUATION")
    print("=" * 60)

    print(f"\nTest examples: {number_of_examples}")
    print(f"Model: {Path(model_path).name}")

    print(f"Classification threshold: {SCORE_THRESHOLD}")
    print(f"F-beta beta: {BETA}")

    print("\nEvaluation metrics:")
    print("-" * 45)

    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name.upper():<25}: {value:.4f}")

        else:
            print(f"{name.upper():<25}: Not available")

    # --------------------------------------------------------
    # Classification distribution
    # --------------------------------------------------------

    print("\nClassification distribution:")
    print("-" * 45)

    print(
        f"Predicted correct:   {np.sum(predicted_labels == 1)}"
    )

    print(
        f"Predicted incorrect: {np.sum(predicted_labels == 0)}"
    )

    # --------------------------------------------------------
    # Prediction performance
    # --------------------------------------------------------

    print("\nPrediction performance:")
    print("-" * 45)

    print(f"Total time:       {elapsed:.2f} seconds")
    print(f"Samples/minute:   {samples_per_minute:.2f}")

    print("\n" + "=" * 60)


# ============================================================
# 7. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate the ScaLA Swedish grammaticality model."
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to the ScaLA test Parquet file."
    )

    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the trained ScaLA SVR pipeline."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of sentences processed per batch."
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    evaluate(
        input_path=args.input,
        model_path=args.model,
        batch_size=args.batch_size
    )