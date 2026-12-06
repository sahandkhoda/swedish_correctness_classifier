"""
SWEDISH GRAMMATICALITY PREDICTION - SCALA

Prediction pipeline:

    1. Load ScaLA Parquet input using scala_prediction_loader().
    2. Validate sentence text and IDs.
    3. Extract ModernBERT embeddings.
    4. Load the trained SVR pipeline.
    5. Generate grammaticality scores.
    6. Clip scores to [0, 1].
    7. Convert scores into binary classifications.
    8. Save predictions as JSONL.
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import argparse

from pathlib import Path

import numpy as np
import joblib

from config.common_config import (
    BATCH_SIZE,
    MIN_SCORE,
    MAX_SCORE
)

from config.scala_config import (
    MODEL,
    OUTPUT_SCORES,
    SCORE_THRESHOLD
)

from utils.directories import ROOT_DIR

from utils.encoder import (
    load_encoder,
    embed
)

from utils.data_loader.scala_loader import (
    scala_prediction_loader
)

from utils.save_predictions import (
    save_predictions
)


# ============================================================
# 2. SHARED PREDICTION FUNCTION
# ============================================================

def predict_texts(
    texts,
    model_path=MODEL,
    batch_size=BATCH_SIZE
):
    """
    Generate grammaticality scores directly from sentences.

    Used by:
        - predict()
        - evaluate_scala.py

    Returns:
        NumPy array containing predicted scores in [0, 1].
    """

    # --------------------------------------------------------
    # Load ModernBERT
    # --------------------------------------------------------

    print("\nLoading ModernBERT...")

    tokenizer, encoder = load_encoder()

    # --------------------------------------------------------
    # Extract embeddings
    # --------------------------------------------------------

    print("\nExtracting sentence embeddings...")

    embeddings = embed(
        texts,
        tokenizer,
        encoder,
        batch_size
    )

    # --------------------------------------------------------
    # Load trained SVR model
    # --------------------------------------------------------

    model_path = Path(model_path)

    # Resolve relative model paths from the project root.
    if not model_path.is_absolute():

        model_path = ROOT_DIR / model_path

    # Ensure that the requested model exists.
    if not model_path.is_file():

        raise FileNotFoundError(
            f"Trained ScaLA model not found: {model_path}\n"
            "Run training before prediction."
        )

    print(f"\nLoading trained model: {model_path.name}")

    # Load the complete StandardScaler + SVR pipeline.
    regressor = joblib.load(model_path)

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print("\nPredicting grammaticality scores...")

    predictions = regressor.predict(embeddings)

    # --------------------------------------------------------
    # Clip predicted scores
    # --------------------------------------------------------

    # SVR is a regression model and can produce predictions
    # outside the intended grammaticality score range.
    # Restrict all predictions to [0, 1].
    predictions = np.clip(
        predictions,
        MIN_SCORE,
        MAX_SCORE
    )

    return predictions


# ============================================================
# 3. STANDALONE PREDICTION FUNCTION
# ============================================================

def predict(
    input_path,
    output_path=OUTPUT_SCORES,
    model_path=MODEL,
    batch_size=BATCH_SIZE
):
    """
    Generate grammaticality predictions from a Parquet file.

    Uses:
        scala_prediction_loader() for input loading.
        predict_texts() for the actual prediction pipeline.

    Saves:
        id
        score
        predicted_label
    """

    # --------------------------------------------------------
    # Load input
    # --------------------------------------------------------

    print("\nLoading input data...")

    # Use the shared ScaLA prediction loader.
    rows = scala_prediction_loader(input_path)

    # Extract sentences while preserving their original order.
    texts = [row["text"] for row in rows]

    print(f"Loaded sentences: {len(texts)}")

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    predictions = predict_texts(
        texts,
        model_path,
        batch_size
    )

    # --------------------------------------------------------
    # Validate predictions
    # --------------------------------------------------------

    if len(predictions) != len(rows):
        raise ValueError(
            "Number of predictions does not match "
            "the number of input sentences."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Predictions contain invalid values."
        )

    # --------------------------------------------------------
    # Convert scores into binary classifications
    # --------------------------------------------------------

    predicted_labels = np.where(
        predictions >= SCORE_THRESHOLD,
        "correct",
        "incorrect"
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    save_predictions(
        output_path,
        predictions,
        predicted_labels,
        rows
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\nPrediction completed.")
    print(f"Predictions saved to: {output_path}")
    print(f"Number of predictions: {len(predictions)}")
    print(f"Predicted correct:   {np.sum(predicted_labels == 'correct')}")
    print(f"Predicted incorrect: {np.sum(predicted_labels == 'incorrect')}")


# ============================================================
# 4. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Predict Swedish grammaticality using ScaLA."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input Parquet file containing text and optional ID."
    )

    parser.add_argument(
        "--output",
        default=str(OUTPUT_SCORES),
        help="Output JSONL file containing predictions."
    )

    parser.add_argument(
        "--model",
        default=str(MODEL),
        help="Path to the trained ScaLA SVR pipeline."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Number of sentences processed per batch."
    )

    args = parser.parse_args()

    if args.batch_size < 1:

        parser.error(
            "--batch-size must be at least 1."
        )

    predict(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        batch_size=args.batch_size
    )