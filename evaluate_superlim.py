"""
Swedish Grammaticality Evaluation - Dalaj-GED-SuperLim

Evaluation pipeline:
    1. Load the official SuperLim test JSONL dataset.
    2. Validate sentences and grammaticality labels.
    3. Convert labels into numerical reference scores.
    4. Generate unique IDs for test examples.
    5. Create temporary JSONL prediction input.
    6. Run predict_superlim.py.
    7. Match predictions using example IDs.
    8. Calculate evaluation metrics.
    9. Report runtime and prediction throughput.

Metrics:
    Spearman:           Ranking correlation.
    ROC-AUC:            Binary discrimination performance.
    MAE:                Mean absolute error.
    RMSE:               Root mean squared error.
    Accuracy:           Classification accuracy.
    F0.5:               Precision-weighted F-score.
    Krippendorff Alpha: Nominal agreement.

The official SuperLim test split is used for evaluation.


=======================================================
                 SUPERLIM EVALUATION
=======================================================

Test examples: 4371
Model: svr.joblib_superlim

Evaluation metrics:
---------------------------------------------
SPEARMAN              : 0.6858
ROC_AUC               : 0.8957
MAE                   : 0.2727
RMSE                  : 0.3639
ACCURACY              : 0.8165
F0.5                  : 0.8102
KRIPPENDORFF_ALPHA    : 0.6323

Prediction performance:
---------------------------------------------
Total time:       533.05 seconds
Samples/minute:   492.00

============================================================
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import argparse
import json
import subprocess
import sys
import tempfile
import time

from pathlib import Path    # file and directory path handling
import numpy as np          # numerical operations and array handling

from scipy.stats import spearmanr   # spearman rank correlation evaluation

from sklearn.metrics import (   # metrics for model evaluation
    mean_absolute_error,        # mean absolute error
    mean_squared_error,         # mean squared error
    roc_auc_score,              # roc area under the curve
    accuracy_score,             # accuracy
    fbeta_score,                # fbeta
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data" / "dalaj-ged-superlim"

DEFAULT_INPUT = DATA_DIR / "dalaj-ged-superlim_test.jsonl"

DEFAULT_MODEL = ROOT_DIR / "svr.joblib_superlim"

DEFAULT_OUTPUT = ROOT_DIR / "scores_superlim.jsonl"

PREDICT_SCRIPT = ROOT_DIR / "predict_superlim.py"

SCORE_THRESHOLD = 0.5

LABEL_TO_SCORE = {
    "incorrect": 0.0,
    "correct": 1.0,
}


# ============================================================
# 3. LOAD AND VALIDATE TEST DATA
# ============================================================

def load_test_data(path):
    """
    Load and validate the official SuperLim test dataset.

    Expected fields:
        sentence
        label
        meta

    The metadata is retained but not used for prediction.

    Returns:
        List of dictionaries containing:
            id
            text
            label
            score
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Test dataset not found: {path}"
        )

    print(f"\nLoading test dataset: {path.name}")

    rows = []

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}."
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object at line {line_number}."
                )

            # ------------------------------------------------
            # Validate sentence
            # ------------------------------------------------

            sentence = row.get("sentence")

            if (
                not isinstance(sentence, str)
                or not sentence.strip()
            ):
                raise ValueError(
                    f"Invalid sentence at line {line_number}."
                )

            # ------------------------------------------------
            # Validate label
            # ------------------------------------------------

            label = row.get("label")

            if not isinstance(label, str):
                raise ValueError(
                    f"Invalid label at line {line_number}."
                )

            label = label.strip().lower()

            if label not in LABEL_TO_SCORE:
                raise ValueError(
                    f"Unknown label '{label}' "
                    f"at line {line_number}."
                )

            # ------------------------------------------------
            # Generate ID
            # ------------------------------------------------

            # SuperLim does not provide an explicit example ID.
            # The original row order is used to create unique IDs.
            identifier = str(len(rows))

            rows.append({
                "id": identifier,
                "text": sentence.strip(),
                "label": label,
                "score": LABEL_TO_SCORE[label],
            })

    if not rows:
        raise ValueError(
            "The test dataset contains no valid examples."
        )

    correct = sum(
        row["label"] == "correct"
        for row in rows
    )

    incorrect = sum(
        row["label"] == "incorrect"
        for row in rows
    )

    print(f"Test examples: {len(rows)}")
    print(f"Correct: {correct}")
    print(f"Incorrect: {incorrect}")

    return rows


# ============================================================
# 4. RUN PREDICTIONS
# ============================================================

def run_predictions(
    rows,
    model_path,
    batch_size,
    output_path
):
    """
    Run predict_superlim.py on the test sentences.

    Temporary JSONL input is created because the prediction
    script expects id and text rather than sentence and label.

    The predictions are saved to output_path.

    Returns:
        predictions: Dictionary mapping IDs to scores.
        elapsed: Total prediction runtime.
    """

    if not PREDICT_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Prediction script not found: {PREDICT_SCRIPT}"
        )

    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run train_superlim.py first."
        )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Create temporary prediction input
    # --------------------------------------------------------

    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        input_file = temp_dir / "test_input.jsonl"

        # Convert the original SuperLim representation
        # into the standard prediction input format.
        with open(
            input_file,
            "w",
            encoding="utf-8"
        ) as file:

            for row in rows:

                record = {
                    "id": row["id"],
                    "text": row["text"],
                }

                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

        # ----------------------------------------------------
        # Construct prediction command
        # ----------------------------------------------------

        command = [
            sys.executable,
            str(PREDICT_SCRIPT),
            "--input",
            str(input_file),
            "--output",
            str(output_path),
            "--model",
            str(model_path),
            "--batch-size",
            str(batch_size),
        ]

        print("\nRunning SuperLim predictions...")

        start_time = time.perf_counter()

        subprocess.run(
            command,
            cwd=ROOT_DIR,
            check=True
        )

        elapsed = time.perf_counter() - start_time

    # --------------------------------------------------------
    # Load prediction results
    # --------------------------------------------------------

    if not output_path.is_file():
        raise RuntimeError(
            "Prediction script did not create an output file."
        )

    predictions = {}

    with open(
        output_path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid prediction JSON at line {line_number}."
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Invalid prediction object at line {line_number}."
                )

            if "id" not in row or "score" not in row:
                raise ValueError(
                    f"Missing prediction ID or score "
                    f"at line {line_number}."
                )

            identifier = str(row["id"])

            try:
                score = float(row["score"])

            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid prediction score for ID {identifier}."
                ) from error

            if not np.isfinite(score):
                raise ValueError(
                    f"Non-finite prediction for ID {identifier}."
                )

            if not 0.0 <= score <= 1.0:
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
# 5. KRIPPENDORFF'S ALPHA
# ============================================================

def calculate_krippendorff_alpha(reference, predicted):
    """
    Calculate nominal Krippendorff's Alpha for two
    categorical annotations per example.

    Reference and predicted arrays must contain binary labels.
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

    observed_disagreement = np.mean(
        reference != predicted
    )

    combined = np.concatenate([
        reference,
        predicted
    ])

    _, counts = np.unique(
        combined,
        return_counts=True
    )

    total = len(combined)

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
# 6. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(rows, predictions):
    """
    Compare predicted grammaticality scores with
    the reference labels from the SuperLim test set.
    """

    # Reference scores.
    y_true = np.array([
        row["score"]
        for row in rows
    ], dtype=float)

    # Retrieve predictions in exactly the same order.
    y_pred = np.array([
        predictions[row["id"]]
        for row in rows
    ], dtype=float)

    # Convert regression scores into binary predictions.
    predicted_labels = (
        y_pred >= SCORE_THRESHOLD
    ).astype(int)

    reference_labels = y_true.astype(int)

    # --------------------------------------------------------
    # Spearman correlation
    # --------------------------------------------------------

    spearman = spearmanr(
        y_true,
        y_pred
    ).correlation

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    if len(np.unique(reference_labels)) == 2:

        auc = roc_auc_score(
            reference_labels,
            y_pred
        )

    else:
        auc = float("nan")

    # --------------------------------------------------------
    # Regression metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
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
# 7. MAIN EVALUATION FUNCTION
# ============================================================

def evaluate(
    input_path,
    model_path,
    output_path,
    batch_size
):
    """
    Complete SuperLim evaluation workflow.
    """

    # --------------------------------------------------------
    # Load official test data
    # --------------------------------------------------------

    rows = load_test_data(input_path)

    # --------------------------------------------------------
    # Run predictions
    # --------------------------------------------------------

    predictions, elapsed = run_predictions(
        rows=rows,
        model_path=model_path,
        batch_size=batch_size,
        output_path=output_path,
    )

    # --------------------------------------------------------
    # Verify prediction IDs
    # --------------------------------------------------------

    expected_ids = {
        row["id"] for row in rows
    }

    predicted_ids = set(
        predictions.keys()
    )

    if expected_ids != predicted_ids:

        missing = expected_ids - predicted_ids

        unexpected = predicted_ids - expected_ids

        raise ValueError(
            "Prediction IDs do not match test IDs.\n"
            f"Missing predictions: {len(missing)}\n"
            f"Unexpected predictions: {len(unexpected)}"
        )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        rows,
        predictions
    )

    # --------------------------------------------------------
    # Calculate prediction throughput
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
    print("             SUPERLIM EVALUATION")
    print("=" * 60)

    print(f"\nTest examples: {number_of_examples}")

    print(f"Model: {Path(model_path).name}")

    print("\nEvaluation metrics:")
    print("-" * 45)

    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name.upper():<22}: {value:.4f}")

        else:
            print(f"{name.upper():<22}: Not available")

    print("\nPrediction performance:")
    print("-" * 45)

    print(f"Total time:       {elapsed:.2f} seconds")

    print(f"Samples/minute:   {samples_per_minute:.2f}")

    print("\n" + "=" * 60)

    print(f"\nPredictions saved to: {output_path}")


# ============================================================
# 8. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Evaluate the SuperLim grammaticality model."
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Official SuperLim test JSONL file."
    )

    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the trained SuperLim SVR pipeline."
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Destination for prediction results."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of sentences processed per batch."
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error(
            "--batch-size must be at least 1."
        )

    evaluate(
        input_path=args.input,
        model_path=args.model,
        output_path=args.output,
        batch_size=args.batch_size
    )
