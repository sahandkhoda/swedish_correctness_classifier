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

from utils.data_loader.data_loader import load_data_scala

from train.train_scala import (
    SCORE_THRESHOLD,
    LABEL_TO_SCORE,
    BETA,

    calculate_krippendorff_alpha,
    calculate_metrics
)

from predict.predict_scala import(
    DEFAULT_MODEL,
    MIN_SCORE,
    MAX_SCORE,
    REQUIRED_FIELDS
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

    Expected fields:
        text             : Swedish sentence
        label            : correct / incorrect
        corruption_type  : null / flip_neighbours / delete

    The corruption_type field is optional because it can
    legitimately contain null values. It is not used during evaluation.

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

    # Identify required columns that are missing.
    missing_fields = [
        field
        for field in REQUIRED_FIELDS
        if field not in dataframe.columns
    ]

    if missing_fields:
        raise ValueError(
            f"Missing required fields: {missing_fields}\n"
            f"Available fields: {list(dataframe.columns)}"
        )

    # Ensure that filtering did not remove every example.
    if dataframe.empty:
        raise ValueError("The test dataset contains no examples.")

    # --------------------------------------------------------
    # Validate text and labels
    # --------------------------------------------------------

    # Work on a copy to avoid modifying the original DataFrame.
    dataframe = dataframe.copy()

    # Remove leading and trailing whitespace from sentences.
    dataframe["text"] = (
        dataframe["text"]
        .astype("string")
        .str.strip()
    )

    # Reject records with missing sentence values.
    if dataframe["text"].isna().any():
        raise ValueError(
            "The test dataset contains missing sentences."
        )

    # Reject records containing empty sentences.
    if (dataframe["text"] == "").any():
        raise ValueError(
            "The test dataset contains empty sentences."
        )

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
    print(f"Correct: {(dataframe['label'] == 'correct').sum()}")
    print(f"Incorrect: {(dataframe['label'] == 'incorrect').sum()}")

    return dataframe


# ============================================================
# 4. RUN PREDICTIONS
# ============================================================

def run_predictions(dataframe, model_path, batch_size):
    """
    Run predict_scala.py on the ScaLA test dataset.

    Since predict_scala.py expects JSONL rather than Parquet,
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
        # required by predict_scala.py.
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

                try:
                    record = json.loads(line)

                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid prediction JSON at line {line_number}."
                    ) from error

                # Each prediction must contain both an ID and a score.
                if "id" not in record or "score" not in record:
                    raise ValueError(
                        f"Invalid prediction at line {line_number}."
                    )

                identifier = str(record["id"])

                try:
                    score = float(record["score"])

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

    Continuous predictions are used for regression metrics
    and ROC-AUC.

    Binary predictions are generated using the same threshold
    as training and used for accuracy and F-beta.

    Returns:
        Dictionary containing all evaluation metrics.
    """

    # Extract the reference scores from the test dataset.
    y_true = dataframe["score"].to_numpy(dtype=float)

    # Retrieve predictions in exactly the same order as the reference data.
    y_score = np.array(
        [
            predictions[identifier]
            for identifier in dataframe["id"]
        ],
        dtype=float
    )

    # --------------------------------------------------------
    # Convert continuous scores into binary classifications
    # --------------------------------------------------------

    # Apply the same classification threshold used during training.
    y_pred = (
        y_score >= SCORE_THRESHOLD
    ).astype(int)

    # Reference labels are already encoded as 0 and 1.
    y_true_binary = y_true.astype(int)

    # --------------------------------------------------------
    # Regression metrics
    # --------------------------------------------------------

    # Calculate the average absolute difference between predictions
    # and reference scores.
    mae = mean_absolute_error(
        y_true,
        y_score
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            y_score
        )
    )

    # --------------------------------------------------------
    # Classification and agreement metrics
    # --------------------------------------------------------

    # ROC-AUC requires both correct and incorrect examples.
    if len(np.unique(y_true_binary)) == 2:

        # Use continuous scores rather than binary predictions.
        # This measures the model's ability to rank correct sentences
        # above incorrect sentences.
        roc_auc = roc_auc_score(
            y_true_binary,
            y_score
        )

    else:
        # Return NaN when the test data contains only one class.
        roc_auc = float("nan")


    # --------------------------------------------------------
    # Spearman Correlation
    # --------------------------------------------------------

    # Measure how well predicted scores preserve the reference ranking.
    spearman = spearmanr(
        y_true,
        y_score
    ).correlation

    # --------------------------------------------------------
    # Classification and agreement metrics
    # --------------------------------------------------------

    # Calculate the proportion of correctly classified sentences.
    accuracy = accuracy_score(
        y_true_binary,
        y_pred
    )

    fbeta = fbeta_score(
        y_true_binary,
        y_pred,
        beta=BETA,
        average="binary",
        zero_division=0
    )

    alpha = calculate_krippendorff_alpha(
        y_true,
        y_score
    )

    # --------------------------------------------------------
    # Return evaluation metrics
    # --------------------------------------------------------

    # Return all evaluation metrics in one dictionary.
    return {
        "spearman": spearman,
        "roc_auc": roc_auc,
        "mae": mae,
        "rmse": rmse,
        "accuracy": accuracy,
        "fbeta": fbeta,
        "krippendorff_alpha": alpha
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
    print("\n" + "=" * 60)
    print("                 SCALA EVALUATION")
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

    # Convert scores into binary predictions using the training threshold.
    predicted_scores = np.array(
        [
            predictions[identifier]
            for identifier in dataframe["id"]
        ],
        dtype=float
    )

    predicted_labels = (
        predicted_scores >= SCORE_THRESHOLD
    ).astype(int)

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

    # Display execution time and prediction throughput.
    print("\nPrediction performance:")
    print("-" * 45)

    print(f"Total time:       {elapsed:.2f} seconds")
    print(f"Samples/minute:   {samples_per_minute:.2f}")

    print("\n" + "=" * 60)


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

    # Validate the batch size before starting evaluation.
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    # Start the complete evaluation workflow.
    evaluate(
        input_path=args.input,
        model_path=args.model,
        batch_size=args.batch_size
    )
