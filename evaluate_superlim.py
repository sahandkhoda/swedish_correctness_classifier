
"""
Evaluate a grammaticality prediction model on the baseline test set.

The script:

1. Runs predict.py on the benchmark test data.
2. Measures the complete prediction runtime.
3. Loads the reference labels.
4. Matches predictions using example IDs.
5. Calculates Spearman correlation and ROC-AUC.
6. Reports runtime and prediction throughput.

The evaluator is independent of the training dataset.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import argparse
import json
import math
import subprocess
import sys
import time

from pathlib import Path

from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score


# ============================================================
# 2. CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

DEFAULT_INPUT = ROOT_DIR / "data" / "baseline" / "test.jsonl"

DEFAULT_LABELS = ROOT_DIR / "data" / "baseline" / "test_labels.jsonl"

DEFAULT_OUTPUT = ROOT_DIR / "scores_superlim.jsonl"

PREDICT_SCRIPT = ROOT_DIR / "predict.py"


# ============================================================
# 3. LOAD JSONL DATA
# ============================================================

def load_jsonl(path):
    """Load JSONL records and validate their IDs."""

    rows = []
    seen_ids = set()

    with open(path, encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path}, line {line_number}."
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object in {path}, line {line_number}."
                )

            if "id" not in row:
                raise ValueError(
                    f"Missing ID in {path}, line {line_number}."
                )

            if row["id"] in seen_ids:
                raise ValueError(
                    f"Duplicate ID in {path}, line {line_number}: "
                    f"{row['id']}"
                )

            seen_ids.add(row["id"])
            rows.append(row)

    return rows


# ============================================================
# 4. VALIDATE REFERENCE LABELS
# ============================================================

def validate_labels(rows):
    """Validate benchmark reference scores and categorical labels."""

    for row in rows:

        if "score" not in row or "label" not in row:
            raise ValueError(
                f"Reference example {row['id']} is missing score or label."
            )

        try:
            score = float(row["score"])

        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid reference score for ID {row['id']}."
            )

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(
                f"Reference score outside [0, 1] for ID {row['id']}."
            )

        if row["label"] not in ("good", "poor"):
            raise ValueError(
                f"Invalid reference label for ID {row['id']}: "
                f"{row['label']}"
            )


# ============================================================
# 5. VALIDATE PREDICTIONS
# ============================================================

def validate_predictions(rows):
    """Validate predicted grammaticality scores."""

    predictions = {}

    for row in rows:

        if "score" not in row:
            raise ValueError(
                f"Missing predicted score for ID {row['id']}."
            )

        try:
            score = float(row["score"])

        except (TypeError, ValueError):
            raise ValueError(
                f"Invalid predicted score for ID {row['id']}."
            )

        if not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(
                f"Predicted score outside [0, 1] for ID {row['id']}."
            )

        predictions[row["id"]] = score

    return predictions


# ============================================================
# 6. EVALUATE MODEL
# ============================================================

def evaluate(labels, predictions):
    """Calculate Spearman correlation and ROC-AUC."""

    # Match the predictions and reference scores by ID.
    ids = sorted(labels)

    reference_scores = [
        float(labels[i]["score"])
        for i in ids
    ]

    predicted_scores = [
        predictions[i]
        for i in ids
    ]

    # Calculate rank correlation.
    spearman = spearmanr(
        reference_scores,
        predicted_scores
    ).correlation

    # Convert the reference categorical labels into binary targets.
    binary_targets = [
        labels[i]["label"] == "good"
        for i in ids
    ]

    # ROC-AUC requires both classes to be present.
    if len(set(binary_targets)) == 2:

        auc = roc_auc_score(
            binary_targets,
            predicted_scores
        )

    else:
        auc = float("nan")

    return spearman, auc, len(ids)


# ============================================================
# 7. RUN PREDICTION AND EVALUATION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Evaluate the SuperLim-trained prediction model."
    )

    parser.add_argument(
        "--repo",
        default=str(ROOT_DIR),
        help="Directory containing predict.py."
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Benchmark test JSONL."
    )

    parser.add_argument(
        "--labels",
        default=str(DEFAULT_LABELS),
        help="Benchmark reference labels JSONL."
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Output predictions JSONL."
    )

    parser.add_argument(
        "--model",
        default=None,
        help="Optional path to the trained SVR model."
    )

    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    input_file = Path(args.input).resolve()
    labels_file = Path(args.labels).resolve()
    output_file = Path(args.output).resolve()

    predict_script = repo / "predict.py"

    # Check that all required files exist.
    for path in (input_file, labels_file, predict_script):

        if not path.is_file():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )

    output_file.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Run prediction and measure total runtime.
    # --------------------------------------------------------

    command = [
        sys.executable,
        str(predict_script),
        "--input",
        str(input_file),
        "--output",
        str(output_file)
    ]

    if args.model is not None:

        command.extend([
            "--model",
            str(Path(args.model).resolve())
        ])

    print("Running prediction...")

    start_time = time.perf_counter()

    subprocess.run(
        command,
        cwd=repo,
        check=True
    )

    elapsed = time.perf_counter() - start_time

    # --------------------------------------------------------
    # Load reference labels and predictions.
    # --------------------------------------------------------

    print("\nLoading reference labels...")

    label_rows = load_jsonl(labels_file)

    print("Loading predictions...")

    prediction_rows = load_jsonl(output_file)

    validate_labels(label_rows)

    labels = {
        row["id"]: row
        for row in label_rows
    }

    predictions = validate_predictions(prediction_rows)

    # --------------------------------------------------------
    # Verify that every example has exactly one prediction.
    # --------------------------------------------------------

    if predictions.keys() != labels.keys():

        missing = labels.keys() - predictions.keys()
        unexpected = predictions.keys() - labels.keys()

        raise ValueError(
            "Prediction IDs do not match reference IDs.\n"
            f"Missing predictions: {len(missing)}\n"
            f"Unexpected predictions: {len(unexpected)}"
        )

    # --------------------------------------------------------
    # Calculate evaluation metrics.
    # --------------------------------------------------------

    spearman, auc, sample_count = evaluate(
        labels,
        predictions
    )

    samples_per_minute = sample_count / elapsed * 60

    # --------------------------------------------------------
    # Display results.
    # --------------------------------------------------------

    print("\nEvaluation results")
    print("=" * 55)
    print(f"Test examples:       {sample_count}")
    print(f"Spearman:            {spearman:.4f}")

    if math.isfinite(auc):
        print(f"ROC-AUC:             {auc:.4f}")
    else:
        print("ROC-AUC:             Not available")

    print(f"Runtime:             {elapsed:.2f} seconds")
    print(f"Samples per minute:  {samples_per_minute:.0f}")
    print("=" * 55)
    print(f"\nPredictions saved to: {output_file}")


# ============================================================
# 8. RUN EVALUATION
# ============================================================

if __name__ == "__main__":
    main()
