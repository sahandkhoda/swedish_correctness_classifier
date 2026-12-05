"""
SWEDISH GRAMMATICALITY EVALUATION - SCALA

Evaluates a trained ScaLA model using the official test dataset.

Evaluation pipeline:

    1. Load the ScaLA test Parquet file.
    2. Validate the text and grammaticality labels.
    3. Convert labels into numerical reference scores.
    4. Generate predictions using predict_texts().
    5. Calculate evaluation metrics using calculate_metrics().
    6. Calculate all evaluation metrics.
    7. Display evaluation results and prediction performance.

The prediction implementation is imported directly from
predict_scala.py.

All evaluation metrics are imported from
utils.calculate_metrics.py.

This avoids duplicating functionality.


============================================================
                 SCALA EVALUATION
============================================================

Test examples: 2048
Model: svr_scala.joblib
Classification threshold: 0.5
F-beta: 1.0

Evaluation metrics:
---------------------------------------------
SPEARMAN                 : 0.5541
ROC_AUC                  : 0.8197
MAE                      : 0.3273
RMSE                     : 0.4172
ACCURACY                 : 0.7334
FBETA                    : 0.7331
KRIPPENDORFF_ALPHA       : 0.4669

Classification distribution:
---------------------------------------------
Predicted correct:   1022
Predicted incorrect: 1026

Prediction performance:
---------------------------------------------
Total time:       242.46 seconds
Samples/minute:   506.80

============================================================

"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import argparse
import json

import time

from pathlib import Path

import numpy as np

from config.common_config import BATCH_SIZE

from config.scala_config import (
    TEST_FILE,
    MODEL,
    OUTPUT_SCORES,
    BETA,
    SCORE_THRESHOLD
)

# Dataset-specific loader.
from utils.data_loader.scala_loader import (
    scala_loader
)

# Shared evaluation metrics.
from utils.calculate_metrics import (
    calculate_metrics
)

# Shared prediction functionality.
from predict_dir.predict_scala import (
    predict_texts
)


# ============================================================
# 2. MAIN EVALUATION FUNCTION
# ============================================================

def evaluate(
    input_path=TEST_FILE,
    model_path=MODEL,
    output_path=OUTPUT_SCORES,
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
        
        output_path:
            Destination for the prediction JSONL file.

        batch_size:
            Number of sentences processed per batch.
    
    Returns:
            Dictionary containing all evaluation metrics.
    """

    # --------------------------------------------------------
    # Validate batch size
    # --------------------------------------------------------

    if batch_size < 1:
        raise ValueError(
            "Batch size must be at least 1."
        )


    # --------------------------------------------------------
    # Load test dataset
    # --------------------------------------------------------

    print("\nLoading official ScaLA test dataset...")

    # Use the existing ScaLA loader.
    rows = scala_loader(input_path)

    number_of_examples = len(rows)

    print(f"\nTest examples: {number_of_examples}")


    # --------------------------------------------------------
    # Extract sentences and grammaticality scores
    # --------------------------------------------------------

    texts = [row["text"] for row in rows]

    y_true = np.array([row["score"] for row in rows], dtype=float)


    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print("\nRunning ScaLA predictions...")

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
    # Validate predictions
    # --------------------------------------------------------

    # Ensure that one prediction exists for every test example.
    if len(predictions) != number_of_examples:
        raise ValueError(
            "Number of predictions does not match "
            "the number of test examples."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Predictions contain invalid values."
        )


    # --------------------------------------------------------
    # Calculate evaluation metrics
    # --------------------------------------------------------

    # Use the shared metrics implementation.
    # This is the same implementation used during training.
    metrics = calculate_metrics(
        predictions,
        y_true,
        score_threshold=SCORE_THRESHOLD,
        beta=BETA
    )

    # Convert predictions into binary classifications.
    predicted_labels = np.where(
        predictions >= SCORE_THRESHOLD,
        "correct",
        "incorrect"
    )


    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    output_path = Path(output_path)

    # Create the output directory if necessary.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # ScaLa does not provide a stable ID in the source
    # dataset, so generate an ID from the original row order.
    #
    # The same ordering is maintained in the output.
    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        for index, (score, label) in enumerate(
            zip(predictions, predicted_labels)
        ):

            result = {
                "id": str(index),
                "score": float(score),
                "predicted_label": str(label)
            }

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )


    # --------------------------------------------------------
    # Prediction performance
    # --------------------------------------------------------

    # Calculate processed samples per minute.
    samples_per_minute = (
        number_of_examples / elapsed * 60
        if elapsed > 0
        else float("inf")
    )


    # --------------------------------------------------------
    # Display evaluation results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print("                 SCALA EVALUATION")
    print("=" * 60)
    print(f"\nTest examples: {number_of_examples}")
    print(f"Model: {Path(model_path).name}")
    print(f"Classification threshold: {SCORE_THRESHOLD}")
    print(f"F-beta: {BETA}")


    # --------------------------------------------------------
    # Display evaluation metrics
    # --------------------------------------------------------

    print("\nEvaluation metrics:")
    print("-" * 45)

    for name, value in metrics.items():

        if np.isfinite(value):
            print(f"{name.upper():<25}: {value:.4f}")

        else:
            print(f"{name.upper():<25}: Not available")


    # --------------------------------------------------------
    # Display classification distribution
    # --------------------------------------------------------

    print("\nClassification distribution:")
    print("-" * 45)
    print(f"Predicted correct:   {np.sum(predicted_labels == 'correct')}")
    print(f"Predicted incorrect: {np.sum(predicted_labels == 'incorrect')}")


    # --------------------------------------------------------
    # Display prediction performance
    # --------------------------------------------------------

    print("\nPrediction performance:")
    print("-" * 45)
    print(f"Total time:       {elapsed:.2f} seconds")
    print(f"Samples/minute:   {samples_per_minute:.2f}")
    print("\n" + "=" * 60)

    # Return results to allow further analysis.
    return metrics


# ============================================================
# 3. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    # Define command-line arguments.
    parser = argparse.ArgumentParser(
        description="Evaluate the ScaLA Swedish grammaticality model."
    )

    # Allow a custom test dataset path.
    parser.add_argument(
        "--input",
        default=str(TEST_FILE),
        help="Path to the ScaLA test Parquet file."
    )

    # Allow a custom trained model path.
    parser.add_argument(
        "--model",
        default=str(MODEL),
        help="Path to the trained ScaLA SVR pipeline."
    )

    # Allow the prediction output path to be customized.
    parser.add_argument(
        "--output",
        default=str(OUTPUT_SCORES),
        help="Destination for prediction results."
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
        output_path=args.output,
        batch_size=args.batch_size
    )
