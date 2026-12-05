"""
Swedish Grammaticality Evaluation - Dalaj-GED-SuperLim

Evaluates a trained SuperLim model using the official test dataset.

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
    Mean Absolute Error:  Average absolute prediction error.
    Mean Squared Error:  Average squared prediction error.
    ROC-AUC:             Binary discrimination performance.
    Accuracy:            Classification accuracy.
    F-beta (0.5):        Precision-weighted F-score.
    Spearman:            Ranking correlation.
    RMSE:                Root mean squared error.
    Krippendorff Alpha:  Nominal agreement.

The official SuperLim test split is used for evaluation.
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

from sklearn.metrics import (       # metrics for model evaluation
    mean_absolute_error,            # mean absolute error
    mean_squared_error,             # mean squared error
    roc_auc_score,                  # roc area under the curve
    accuracy_score,                 # classification accuracy
    fbeta_score,                    # F-beta score
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Resolve all default paths relative to this script.
ROOT_DIR = Path(__file__).resolve().parent

DATA_DIR = ROOT_DIR / "data" / "dalaj-ged-superlim"

DEFAULT_INPUT = DATA_DIR / "dalaj-ged-superlim_test.jsonl"

DEFAULT_OUTPUT = ROOT_DIR / "scores_superlim.jsonl"

DEFAULT_MODEL = ROOT_DIR / "svr.joblib_superlim"

PREDICT_SCRIPT = ROOT_DIR / "predict_superlim.py"

# Same classification threshold used during SuperLim training.
SCORE_THRESHOLD = 0.5

# Same F-beta configuration used during SuperLim training.
# beta=0.5 gives more importance to precision than recall.
BETA = 0.5

# Numerical score limits.
MIN_SCORE = 0.0
MAX_SCORE = 1.0

# SuperLim label mapping.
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

    # Check that the specified test dataset exists.
    if not path.is_file():
        raise FileNotFoundError(
            f"Test dataset not found: {path}"
        )

    print(f"\nLoading test dataset: {path.name}")

    rows = []

    # Read the JSONL dataset one record at a time.
    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            # Ignore empty lines.
            if not line.strip():
                continue

            # Parse each line as an individual JSON object.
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

            # Normalize labels by removing whitespace and converting to lowercase.
            label = label.strip().lower()

            # Check that the label is supported by the label mapping.
            if label not in LABEL_TO_SCORE:
                raise ValueError(
                    f"Unknown label '{label}' "
                    f"at line {line_number}."
                )

            # Convert the categorical label into a numerical reference score.
            score = LABEL_TO_SCORE[label]

            # ------------------------------------------------
            # Generate ID
            # ------------------------------------------------

            # SuperLim does not provide an explicit example ID.
            # The original row order is used to create unique IDs.
            identifier = str(len(rows))

            # Store the validated and normalized representation.
            rows.append({
                "id": identifier,
                "text": sentence.strip(),
                "label": label,
                "score": score
            })

    # Prevent evaluation from running on an empty dataset.
    if not rows:
        raise ValueError(
            "The test dataset contains no valid examples."
        )

    # --------------------------------------------------------
    # Dataset statistics
    # --------------------------------------------------------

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

    # Ensure that the prediction script is available.
    if not PREDICT_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Prediction script not found: {PREDICT_SCRIPT}"
        )

    # Convert the model path into a Path object.
    model_path = Path(model_path)

    # Resolve relative model paths from the project directory.
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    # Ensure that the trained model exists before prediction.
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run train_superlim.py first."
        )

    # Resolve the output path to avoid inconsistencies
    # between the parent process and prediction subprocess.
    output_path = Path(output_path)

    if not output_path.is_absolute():
        output_path = ROOT_DIR / output_path

    # Create the output directory if it does not already exist.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Create temporary prediction input
    # --------------------------------------------------------

    # Automatically remove temporary input files after prediction.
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

            # Preserve the generated IDs and original sentence order.
            for row in rows:

                record = {
                    "id": row["id"],
                    "text": row["text"],
                }

                # Write each test example as a separate JSONL record.
                file.write(
                    json.dumps(
                        record,
                        ensure_ascii=False
                    ) + "\n"
                )

        # ----------------------------------------------------
        # Construct prediction command
        # ----------------------------------------------------

        # Construct the command used to execute predict_superlim.py.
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

        # Start timing before launching the prediction process.
        start_time = time.perf_counter()

        # Execute prediction as a separate Python process.
        # check=True raises an error if prediction fails.
        subprocess.run(
            command,
            cwd=ROOT_DIR,
            check=True
        )

        # Calculate the total time spent running predictions.
        elapsed = time.perf_counter() - start_time

    # --------------------------------------------------------
    # Load prediction results
    # --------------------------------------------------------

    # Verify that the prediction script created its output file.
    if not output_path.is_file():
        raise RuntimeError(
            "Prediction script did not create an output file."
        )

    # Store predictions using their corresponding IDs as keys.
    predictions = {}

    with open(
        output_path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            # Ignore empty lines.
            if not line.strip():
                continue

            # Parse each prediction as an individual JSON object.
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

            # Each prediction must contain an ID, score and predicted label.
            if not all(
                field in row
                for field in ("id", "score", "predicted_label")
            ):
                raise ValueError(
                    f"Missing prediction ID, score or label "
                    f"at line {line_number}."
                )

            identifier = str(row["id"])

            # Convert the prediction score into a numerical value.
            try:
                score = float(row["score"])

            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid prediction score for ID {identifier}."
                ) from error

            # Reject NaN and infinite prediction values.
            if not np.isfinite(score):
                raise ValueError(
                    f"Non-finite prediction for ID {identifier}."
                )

            # Ensure that all predicted scores are within [0, 1].
            if not MIN_SCORE <= score <= MAX_SCORE:
                raise ValueError(
                    f"Prediction outside [0, 1] for ID {identifier}."
                )

            # Validate the predicted categorical label.
            predicted_label = row["predicted_label"]

            if predicted_label not in ("correct", "incorrect"):
                raise ValueError(
                    f"Invalid predicted label for ID {identifier}."
                )

            # Ensure that the predicted label agrees with its score.
            expected_label = (
                "correct"
                if score >= SCORE_THRESHOLD
                else "incorrect"
            )

            if predicted_label != expected_label:
                raise ValueError(
                    f"Predicted label does not match score "
                    f"for ID {identifier}."
                )

            # Prevent duplicate IDs from overwriting predictions.
            if identifier in predictions:
                raise ValueError(
                    f"Duplicate prediction ID: {identifier}"
                )

            # Associate each predicted score with its original ID.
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

    # --------------------------------------------------------
    # Observed disagreement
    # --------------------------------------------------------

    # Calculate the proportion of examples where the two
    # annotations disagree.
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

    _, counts = np.unique(
        combined,
        return_counts=True
    )

    total = len(combined)

    # --------------------------------------------------------
    # Expected disagreement by chance
    # --------------------------------------------------------

    # Calculate the expected disagreement using the
    # marginal category frequencies.
    expected_disagreement = sum(
        count * (total - count)
        for count in counts
    ) / (total * (total - 1))

    if expected_disagreement == 0:
        return float("nan")

    # Calculate nominal Krippendorff's Alpha.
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

    Continuous scores are used for regression metrics
    and ROC-AUC.

    Binary classifications are used for accuracy,
    F-beta and Krippendorff's Alpha.

    Returns:
        Dictionary containing all evaluation metrics.
    """

    # --------------------------------------------------------
    # Prepare reference and predicted scores
    # --------------------------------------------------------

    # Extract reference scores from the test dataset.
    y_true = np.array([
        row["score"]
        for row in rows
    ], dtype=float)

    # Retrieve predictions in exactly the same order as the reference data.
    y_score = np.array([
        predictions[row["id"]]
        for row in rows
    ], dtype=float)

    # Validate reference and predicted values.
    if not np.all(np.isfinite(y_true)):
        raise ValueError(
            "Reference scores contain invalid values."
        )

    if not np.all(np.isfinite(y_score)):
        raise ValueError(
            "Predictions contain invalid values."
        )

    # Keep predicted grammaticality scores within [0, 1].
    y_score = np.clip(
        y_score,
        MIN_SCORE,
        MAX_SCORE
    )

    # --------------------------------------------------------
    # Convert scores into binary labels
    # --------------------------------------------------------

    # Reference labels are encoded as 0 and 1.
    reference_labels = y_true.astype(int)

    # Apply the same classification threshold used during training.
    predicted_labels = (
        y_score >= SCORE_THRESHOLD
    ).astype(int)

    # --------------------------------------------------------
    # Spearman correlation
    # --------------------------------------------------------

    # Measure how well predicted scores preserve the reference ranking.
    spearman = spearmanr(
        y_true,
        y_score
    ).correlation

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    # ROC-AUC requires both correct and incorrect examples.
    if len(np.unique(reference_labels)) == 2:

        # Use continuous scores rather than binary predictions.
        # This measures the ability to rank correct sentences
        # above incorrect sentences.
        auc = roc_auc_score(
            reference_labels,
            y_score
        )

    else:
        # Return NaN when the test data contains only one class.
        auc = float("nan")

    # --------------------------------------------------------
    # Mean Absolute Error (MAE)
    # --------------------------------------------------------

    # Calculate the average absolute difference between predictions
    # and reference scores.
    mae = mean_absolute_error(
        y_true,
        y_score
    )

    # --------------------------------------------------------
    # Mean Squared Error (MSE)
    # --------------------------------------------------------

    # Calculate the average squared difference between predictions
    # and reference scores.
    mse = mean_squared_error(
        y_true,
        y_score
    )

    # Calculate RMSE as an additional regression metric.
    rmse = np.sqrt(mse)

    # --------------------------------------------------------
    # Accuracy
    # --------------------------------------------------------

    # Calculate the proportion of correctly classified sentences.
    accuracy = accuracy_score(
        reference_labels,
        predicted_labels
    )

    # --------------------------------------------------------
    # F-beta Score
    # --------------------------------------------------------

    # Calculate F-beta using the same beta value as training.
    #
    # beta=0.5 gives more importance to precision than recall.
    # zero_division=0 avoids undefined values when there are
    # no positive predictions.
    fbeta = fbeta_score(
        reference_labels,
        predicted_labels,
        beta=BETA,
        average="binary",
        zero_division=0
    )

    # --------------------------------------------------------
    # Krippendorff's Alpha
    # --------------------------------------------------------

    # Measure agreement between reference and predicted labels.
    alpha = calculate_krippendorff_alpha(
        reference_labels,
        predicted_labels
    )

    # --------------------------------------------------------
    # Return all evaluation metrics
    # --------------------------------------------------------

    return {
        "mean_absolute_error": mae,
        "mean_squared_error": mse,
        "roc_auc_score": auc,
        "accuracy_score": accuracy,
        "fbeta_score": fbeta,
        "spearman": spearman,
        "rmse": rmse,
        "krippendorff_alpha": alpha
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

    # Load and validate the official SuperLim test dataset.
    rows = load_test_data(input_path)

    # --------------------------------------------------------
    # Run predictions
    # --------------------------------------------------------

    # Run the prediction pipeline and record its execution time.
    predictions, elapsed = run_predictions(
        rows=rows,
        model_path=model_path,
        batch_size=batch_size,
        output_path=output_path
    )

    # --------------------------------------------------------
    # Verify prediction IDs
    # --------------------------------------------------------

    # Compare expected test IDs with generated prediction IDs.
    expected_ids = {
        row["id"] for row in rows
    }

    predicted_ids = set(
        predictions.keys()
    )

    # Every test example must have exactly one corresponding prediction.
    if expected_ids != predicted_ids:

        # Identify missing and unexpected prediction IDs.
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

    # Compare predictions against the reference labels.
    metrics = calculate_metrics(
        rows,
        predictions
    )

    # --------------------------------------------------------
    # Calculate prediction throughput
    # --------------------------------------------------------

    # Calculate the number of evaluated test examples.
    number_of_examples = len(rows)

    # Calculate prediction throughput in samples per minute.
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

    print(f"Classification threshold: {SCORE_THRESHOLD}")

    print(f"F-beta beta: {BETA}")

    print("\nEvaluation metrics:")
    print("-" * 45)

    # Print each metric with four decimal places when available.
    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name.upper():<25}: {value:.4f}")

        else:
            print(f"{name.upper():<25}: Not available")

    # --------------------------------------------------------
    # Display classification distribution
    # --------------------------------------------------------

    # Convert continuous scores into binary predictions.
    predicted_labels = np.array([
        predictions[row["id"]] >= SCORE_THRESHOLD
        for row in rows
    ])

    print("\nClassification distribution:")
    print("-" * 45)

    print(
        f"Predicted correct:   {np.sum(predicted_labels)}"
    )

    print(
        f"Predicted incorrect: {np.sum(~predicted_labels)}"
    )

    # --------------------------------------------------------
    # Prediction performance
    # --------------------------------------------------------

    # Display execution time and prediction throughput.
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

    # Define command-line arguments for the evaluation script.
    parser = argparse.ArgumentParser(
        description="Evaluate the SuperLim grammaticality model."
    )

    # Allow the official test dataset path to be customized.
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Official SuperLim test JSONL file."
    )

    # Allow a custom trained model to be evaluated.
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the trained SuperLim SVR pipeline."
    )

    # Allow the prediction output path to be customized.
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Destination for prediction results."
    )

    # Set the number of sentences processed in each prediction batch.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Number of sentences processed per batch."
    )

    # Parse the supplied command-line arguments.
    args = parser.parse_args()

    # Validate the batch size before starting evaluation.
    if args.batch_size < 1:
        parser.error(
            "--batch-size must be at least 1."
        )

    # Start the complete evaluation workflow.
    evaluate(
        input_path=args.input,
        model_path=args.model,
        output_path=args.output,
        batch_size=args.batch_size
    )
