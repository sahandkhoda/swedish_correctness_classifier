"""
Swedish Grammaticality Evaluation - ScaLA

Evaluates a trained ScaLA model using the official test dataset.

Workflow:
    1. Load the ScaLA test Parquet file.
    2. Validate the text and grammaticality labels.
    3. Convert labels into numerical reference scores.
    4. Create a temporary JSONL input file.
    5. Run predict.py using the trained ScaLA model.
    6. Compare predictions with reference labels.
    7. Calculate evaluation metrics.

Metrics:
    Spearman: Ranking correlation.
    ROC-AUC:  Ability to distinguish correct and incorrect sentences.
    MAE:      Mean absolute error.
    RMSE:     Root mean squared error.

Prediction timing includes model loading and embedding extraction.


=======================================================
                 SCALA EVALUATION
=======================================================

Test examples: 2048
Model: svr.joblib_scala

Evaluation metrics:
----------------------------------------
SPEARMAN    : 0.5541
ROC_AUC     : 0.8197
MAE         : 0.3273
RMSE        : 0.4172

Prediction performance:
----------------------------------------
Total time:       306.81 seconds
Samples/minute:   400.51

=======================================================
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

from scipy.stats import spearmanr   # spearman rank correlation evaluation

from sklearn.metrics import (   # metrics for model evaluation
    mean_absolute_error,        # mean absolute error
    mean_squared_error,         # mean squared error
    roc_auc_score               # roc area under the curve
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Resolve all default paths relative to this script.
ROOT_DIR = Path(__file__).resolve().parent

# Default ScaLA test dataset.
DEFAULT_INPUT = (
    ROOT_DIR
    / "data"
    / "scala"
    / "test-00000-of-00001.parquet"
)

# Default trained ScaLA model.
DEFAULT_MODEL = ROOT_DIR / "svr.joblib_scala"

# Prediction script.
PREDICT_SCRIPT = ROOT_DIR / "predict_scala.py"

# Map categorical labels to numerical reference scores.
LABEL_TO_SCORE = {
    "incorrect": 0.0,
    "correct": 1.0
}


# ============================================================
# 3. LOAD AND VALIDATE TEST DATA
# ============================================================

def load_test_data(path):
    """
    Load and validate the ScaLA test dataset.

    Expected fields:
        text             : Swedish sentence
        label            : correct / incorrect
        corruption_type  : optional corruption metadata

    The corruption_type field is not used during evaluation.

    Returns:
        DataFrame containing validated text and labels.
    """

    path = Path(path)

    # Check that the specified test dataset exists.
    if not path.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {path}"
        )

    print(f"\nLoading test dataset: {path.name}")

    # Read the Parquet dataset into a pandas DataFrame.
    try:
        dataframe = pd.read_parquet(path)

    except ImportError as error:
        raise ImportError(
            "A Parquet engine is required.\n"
            "Install it using: pip install pyarrow"
        ) from error

    # Only text and grammaticality labels are required.
    required_fields = ["text", "label"]

    # Identify required columns that are missing.
    missing_fields = [
        field
        for field in required_fields
        if field not in dataframe.columns
    ]

    if missing_fields:
        raise ValueError(
            f"Missing required fields: {missing_fields}\n"
            f"Available fields: {list(dataframe.columns)}"
        )

    # Apply the same Swedish-language filtering as training
    # when a language column is available.
    if "language" in dataframe.columns:

        # Retain only records identified as Swedish.
        dataframe = dataframe[
            dataframe["language"].astype(str).str.lower() == "sv"
        ].copy()

    # Ensure that filtering did not remove every example.
    if dataframe.empty:
        raise ValueError("The test dataset contains no examples.")

    # --------------------------------------------------------
    # Validate text and labels
    # --------------------------------------------------------

    # Work on a copy to avoid modifying the original DataFrame.
    dataframe = dataframe.copy()

    # Remove leading and trailing whitespace from sentences.
    dataframe["text"] = dataframe["text"].astype("string").str.strip()

    # Reject records with missing sentence values.
    if dataframe["text"].isna().any():
        raise ValueError("The test dataset contains missing sentences.")

    # Reject records containing empty sentences.
    if (dataframe["text"] == "").any():
        raise ValueError("The test dataset contains empty sentences.")

    # Normalize labels by removing whitespace and converting to lowercase.
    dataframe["label"] = (
        dataframe["label"]
        .astype("string")
        .str.strip()
        .str.lower()
    )

    # Identify labels that are not supported by the label mapping.
    invalid_labels = ~dataframe["label"].isin(LABEL_TO_SCORE)

    if invalid_labels.any():
        # Collect the unique invalid labels for the error message.
        unknown = dataframe.loc[
            invalid_labels, "label"
        ].unique().tolist()

        raise ValueError(
            f"Unknown grammaticality labels: {unknown}"
        )

    # Convert categorical labels into numerical reference scores.
    dataframe["score"] = dataframe["label"].map(LABEL_TO_SCORE)

    # Ensure that reference scores use a numerical data type.
    dataframe["score"] = dataframe["score"].astype(float)

    # Generate unique IDs because ScaLA does not need to provide
    # IDs for the prediction interface.
    dataframe["id"] = [
        str(index)
        for index in range(len(dataframe))
    ]

    # Display the size and class distribution of the test dataset.
    print(f"Test examples: {len(dataframe)}")

    print(
        f"Correct: {(dataframe['label'] == 'correct').sum()}"
    )

    print(
        f"Incorrect: {(dataframe['label'] == 'incorrect').sum()}"
    )

    return dataframe


# ============================================================
# 4. RUN PREDICTIONS
# ============================================================

def run_predictions(dataframe, model_path, batch_size):
    """
    Run predict.py on the ScaLA test dataset.

    Since predict.py expects JSONL rather than Parquet,
    temporary JSONL files are created.

    Returns:
        predictions: Dictionary mapping IDs to predicted scores.
        elapsed: Total prediction time in seconds.
    """

    # Ensure that the prediction script is available.
    if not PREDICT_SCRIPT.exists():
        raise FileNotFoundError(
            f"Prediction script not found: {PREDICT_SCRIPT}"
        )

    # Convert the model path into a Path object.
    model_path = Path(model_path)

    # Resolve relative model paths from the project directory.
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    # Ensure that the trained model exists before prediction.
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run train_scala.py first."
        )

    # --------------------------------------------------------
    # Create temporary input and output files
    # --------------------------------------------------------

    # Automatically remove temporary files after evaluation.
    with tempfile.TemporaryDirectory() as temp_dir:

        temp_dir = Path(temp_dir)

        # Define temporary files for prediction input and output.
        input_file = temp_dir / "test_input.jsonl"
        output_file = temp_dir / "test_predictions.jsonl"

        # Convert the Parquet test data into the JSONL format
        # required by predict.py.
        with open(input_file, "w", encoding="utf-8") as file:

            # Preserve the generated IDs and original sentence order.
            for _, row in dataframe.iterrows():

                record = {
                    "id": row["id"],
                    "text": row["text"]
                }

                # Write each test example as a separate JSONL record.
                file.write(
                    json.dumps(record, ensure_ascii=False) + "\n"
                )

        # ----------------------------------------------------
        # Run prediction script
        # ----------------------------------------------------

        # Construct the command used to execute predict_scala.py.
        command = [
            sys.executable,
            str(PREDICT_SCRIPT),
            "--input",
            str(input_file),
            "--output",
            str(output_file),
            "--model",
            str(model_path),
            "--batch-size",
            str(batch_size)
        ]

        print("\nRunning ScaLA predictions...")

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

        # ----------------------------------------------------
        # Read predictions
        # ----------------------------------------------------

        # Verify that the prediction script created its output file.
        if not output_file.exists():
            raise RuntimeError(
                "Prediction script did not generate an output file."
            )

        # Store predictions using their corresponding IDs as keys.
        predictions = {}

        # Read the generated JSONL predictions.
        with open(output_file, "r", encoding="utf-8") as file:

            for line_number, line in enumerate(file, start=1):

                # Ignore empty lines in the prediction file.
                if not line.strip():
                    continue

                record = json.loads(line)

                # Each prediction must contain both an ID and a score.
                if "id" not in record or "score" not in record:
                    raise ValueError(
                        f"Invalid prediction at line {line_number}."
                    )

                identifier = str(record["id"])
                score = float(record["score"])

                # Reject NaN and infinite prediction values.
                if not np.isfinite(score):
                    raise ValueError(
                        f"Non-finite prediction for ID {identifier}."
                    )

                # Ensure that all predicted scores are within [0, 1].
                if not 0.0 <= score <= 1.0:
                    raise ValueError(
                        f"Prediction outside [0, 1] for ID {identifier}."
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
# 5. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(dataframe, predictions):
    """
    Compare predicted scores with the ScaLA reference labels.

    Returns:
        Dictionary containing evaluation metrics.
    """

    # Extract the reference scores from the test dataset.
    y_true = dataframe["score"].to_numpy(dtype=float)

    # Retrieve predictions in exactly the same order as the reference data.
    y_pred = np.array(
        [
            predictions[identifier]
            for identifier in dataframe["id"]
        ],
        dtype=float
    )

    # --------------------------------------------------------
    # Spearman correlation
    # --------------------------------------------------------

    # Measure how well predicted scores preserve the reference ranking.
    spearman = spearmanr(
        y_true,
        y_pred
    ).correlation

    # --------------------------------------------------------
    # ROC-AUC
    # --------------------------------------------------------

    # ROC-AUC requires both correct and incorrect examples.
    if len(np.unique(y_true)) == 2:

        # Measure the model's ability to distinguish the two classes.
        roc_auc = roc_auc_score(
            y_true,
            y_pred
        )

    else:
        # Return NaN when the test data contains only one class.
        roc_auc = float("nan")

    # --------------------------------------------------------
    # Regression metrics
    # --------------------------------------------------------

    # Calculate the average absolute difference between predictions and targets.
    mae = mean_absolute_error(
        y_true,
        y_pred
    )

    # Calculate the square root of the average squared prediction error.
    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )

    # Return all evaluation metrics in one dictionary.
    return {
        "spearman": spearman,
        "roc_auc": roc_auc,
        "mae": mae,
        "rmse": rmse
    }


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

    # Load, filter and validate the official test dataset.
    dataframe = load_test_data(input_path)

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    # Run the prediction pipeline and record its execution time.
    predictions, elapsed = run_predictions(
        dataframe,
        model_path,
        batch_size
    )

    # --------------------------------------------------------
    # Validate prediction IDs
    # --------------------------------------------------------

    # Compare the expected test IDs with the generated prediction IDs.
    expected_ids = set(dataframe["id"])
    predicted_ids = set(predictions.keys())

    # Every test example must have exactly one corresponding prediction.
    if expected_ids != predicted_ids:

        # Identify missing and unexpected prediction IDs.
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

    # Compare predictions against the reference scores.
    metrics = calculate_metrics(
        dataframe,
        predictions
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    # Calculate the number of evaluated test examples.
    number_of_examples = len(dataframe)

    # Calculate prediction throughput in samples per minute.
    samples_per_minute = (
        number_of_examples / elapsed * 60
        if elapsed > 0
        else float("inf")
    )

    # Display the evaluation summary and dataset information.
    print("\n" + "=" * 55)
    print("                 SCALA EVALUATION")
    print("=" * 55)
    print(f"\nTest examples: {number_of_examples}")
    print(f"Model: {Path(model_path).name}")
    print("\nEvaluation metrics:")
    print("-" * 40)

    # Print each metric with four decimal places when available.
    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name.upper():<12}: {value:.4f}")

        else:
            print(f"{name.upper():<12}: Not available")

    # Display execution time and prediction throughput.
    print("\nPrediction performance:")
    print("-" * 40)
    print(f"Total time:       {elapsed:.2f} seconds")
    print(f"Samples/minute:   {samples_per_minute:.2f}")
    print("\n" + "=" * 55)


# ============================================================
# 7. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    # Define command-line arguments for the evaluation script.
    parser = argparse.ArgumentParser(
        description="Evaluate the ScaLA Swedish grammaticality model."
    )

    # Allow the test dataset path to be customized.
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to the ScaLA test Parquet file."
    )

    # Allow a custom trained model to be evaluated.
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the trained ScaLA SVR pipeline."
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

    # Start the complete evaluation workflow.
    evaluate(
        input_path=args.input,
        model_path=args.model,
        batch_size=args.batch_size
    )
