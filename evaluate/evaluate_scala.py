"""
SWEDISH GRAMMATICALITY EVALUATION - SCALA

Evaluates a trained ScaLA model using the official test dataset.

Evaluation pipeline:

    1. Load the ScaLA test Parquet file.
    2. Validate the text and grammaticality labels.
    3. Convert labels into numerical reference scores.
    4. Generate predictions using predict_texts().
    5. Compare predictions with reference labels.
    6. Calculate all evaluation metrics.
    7. Display evaluation results and prediction performance.

The prediction implementation is imported directly from
predict_scala.py.

All evaluation metrics are imported from
utils.calculate_metrics.py.

This avoids duplicating functionality.
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import argparse
import time

from pathlib import Path

import numpy as np

# Shared configuration.
from utils.config import (
    TEST_FILE,
    OUTPUT_MODEL,
    BATCH_SIZE,
    SCORE_THRESHOLD,
    BETA
)

# Dataset-specific loader.
from utils.data_loader.scala_loader import scala_loader

# Shared evaluation metrics.
from utils.calculate_metrics import calculate_metrics

# Shared prediction functionality.
from predict.predict_scala import predict_texts


# ============================================================
# 2. DEFAULT CONFIGURATION
# ============================================================

DEFAULT_INPUT = TEST_FILE

DEFAULT_MODEL = OUTPUT_MODEL


# ============================================================
# 3. MAIN EVALUATION FUNCTION
# ============================================================

def evaluate(
    input_path=DEFAULT_INPUT,
    model_path=DEFAULT_MODEL,
    batch_size=BATCH_SIZE
):
    """
    Complete ScaLA evaluation workflow.

    Loads the test dataset, generates predictions and
    calculates evaluation metrics.

    Parameters:
        input_path:
            Path to the official ScaLA test Parquet file.

        model_path:
            Path to the trained SVR pipeline.

        batch_size:
            Number of sentences processed per batch.
    """

    # --------------------------------------------------------
    # Validate batch size
    # --------------------------------------------------------

    if batch_size < 1:

        raise ValueError(
            "Batch size must be at least 1."
        )

    # --------------------------------------------------------
    # Load and validate test dataset
    # --------------------------------------------------------

    print(
        "\nLoading ScaLA test dataset..."
    )

    # Use the existing ScaLA loader.
    rows = scala_loader(
        input_path
    )

    print(
        f"\nTest examples: {len(rows)}"
    )

    # --------------------------------------------------------
    # Extract sentences and reference scores
    # --------------------------------------------------------

    # Extract the sentences in their original dataset order.
    texts = [
        row["text"]
        for row in rows
    ]

    # Extract the numerical reference grammaticality scores.
    y_true = np.array(
        [
            row["score"]
            for row in rows
        ],
        dtype=float
    )

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print(
        "\nRunning ScaLA predictions..."
    )

    # Start timing the complete prediction pipeline.
    #
    # This includes:
    #   - Loading ModernBERT.
    #   - Extracting sentence embeddings.
    #   - Loading the trained SVR model.
    #   - Generating predictions.
    start_time = time.perf_counter()

    # Reuse the exact same prediction function as
    # standalone prediction.
    predictions = predict_texts(
        texts,
        model_path,
        batch_size
    )

    # Calculate total prediction time.
    elapsed = (
        time.perf_counter() - start_time
    )

    # --------------------------------------------------------
    # Calculate evaluation metrics
    # --------------------------------------------------------

    # Use the shared metrics implementation.
    #
    # This is the same function used during training.
    metrics = calculate_metrics(
        predictions,
        y_true,
        score_threshold=SCORE_THRESHOLD,
        beta=BETA
    )

    # --------------------------------------------------------
    # Classification distribution
    # --------------------------------------------------------

    # Convert continuous scores into binary classifications.
    #
    # 1 = Correct
    # 0 = Incorrect
    predicted_labels = (
        predictions >= SCORE_THRESHOLD
    ).astype(int)

    # --------------------------------------------------------
    # Prediction performance
    # --------------------------------------------------------

    number_of_examples = len(rows)

    # Calculate processed samples per minute.
    samples_per_minute = (
        number_of_examples / elapsed * 60
        if elapsed > 0
        else float("inf")
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print(
        "\n" + "=" * 60
    )

    print(
        "                 SCALA EVALUATION"
    )

    print(
        "=" * 60
    )

    print(
        f"\nTest examples: {number_of_examples}"
    )

    print(
        f"Model: {Path(model_path).name}"
    )

    print(
        f"Classification threshold: {SCORE_THRESHOLD}"
    )

    print(
        f"F-beta beta: {BETA}"
    )

    # --------------------------------------------------------
    # Display evaluation metrics
    # --------------------------------------------------------

    print(
        "\nEvaluation metrics:"
    )

    print(
        "-" * 45
    )

    for name, value in metrics.items():

        if np.isfinite(value):

            print(
                f"{name.upper():<25}: {value:.4f}"
            )

        else:

            print(
                f"{name.upper():<25}: Not available"
            )

    # --------------------------------------------------------
    # Display classification distribution
    # --------------------------------------------------------

    print(
        "\nClassification distribution:"
    )

    print(
        "-" * 45
    )

    print(
        f"Predicted correct:   "
        f"{np.sum(predicted_labels == 1)}"
    )

    print(
        f"Predicted incorrect: "
        f"{np.sum(predicted_labels == 0)}"
    )

    # --------------------------------------------------------
    # Display prediction performance
    # --------------------------------------------------------

    print(
        "\nPrediction performance:"
    )

    print(
        "-" * 45
    )

    print(
        f"Total time:       {elapsed:.2f} seconds"
    )

    print(
        f"Samples/minute:   {samples_per_minute:.2f}"
    )

    print(
        "\n" + "=" * 60
    )

    # Return results to allow further analysis.
    return metrics


# ============================================================
# 4. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    # Define command-line arguments.
    parser = argparse.ArgumentParser(
        description="Evaluate the ScaLA Swedish grammaticality model."
    )

    # Allow a custom test dataset path.
    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help="Path to the ScaLA test Parquet file."
    )

    # Allow a custom trained model path.
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the trained ScaLA SVR pipeline."
    )

    # Allow the embedding batch size to be adjusted.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Number of sentences processed per batch."
    )

    # Parse command-line arguments.
    args = parser.parse_args()

    # Validate batch size.
    if args.batch_size < 1:

        parser.error(
            "--batch-size must be at least 1."
        )

    # Start evaluation.
    evaluate(
        input_path=args.input,
        model_path=args.model,
        batch_size=args.batch_size
    )
