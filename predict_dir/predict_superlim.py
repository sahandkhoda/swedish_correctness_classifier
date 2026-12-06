
"""
SWEDISH GRAMMATICALITY PREDICTION - SUPERLIM

Loads a trained SuperLim SVR model and predicts grammaticality
scores for Swedish sentences.

Prediction pipeline:

    1. Load the pretrained ModernBERT encoder.
    2. Extract sentence embeddings.
    3. Load the trained SuperLim SVR pipeline.
    4. Generate continuous grammaticality predictions.
    5. Clip predictions to [0, 1].

Standalone prediction:

    1. Load and validate input using superlim_prediction_loader().
    2. Generate predictions using predict_texts().
    3. Convert scores into binary classifications.
    4. Save predictions as JSONL.

The ModernBERT encoder and embedding extraction are imported
from utils.encoder.

The prediction function is also used by evaluate_superlim.py.

Input:
    {"id": 1, "text": "Swedish sentence."}

Output:
    {"id": "1", "score": 0.85, "predicted_label": "correct"}

Score interpretation:
    0.0 = Incorrect
    1.0 = Correct

Classification threshold:
    Score >= 0.5 = Correct
    Score <  0.5 = Incorrect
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

from config.superlim_config import (
    MODEL,
    OUTPUT_SCORES,
    SCORE_THRESHOLD
)

from utils.directories import ROOT_DIR

from utils.encoder import (
    load_encoder,
    embed
)

from utils.data_loader.superlim_loader import (
    superlim_prediction_loader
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

    This is the shared SuperLim inference function.

    It is used by:
        - predict()
        - evaluate_superlim.py

    The function performs:

        1. Loading ModernBERT.
        2. Extracting sentence embeddings.
        3. Loading the trained SVR pipeline.
        4. Generating predictions.
        5. Clipping predictions to [0, 1].

    Parameters:
        texts:
            List of Swedish sentences.

        model_path:
            Path to the trained SuperLim SVR pipeline.

        batch_size:
            Number of sentences processed per batch.

    Returns:
        NumPy array containing predicted scores in [0, 1].
    """

    # --------------------------------------------------------
    # Validate input
    # --------------------------------------------------------

    if not texts:
        raise ValueError(
            "No sentences were provided for prediction."
        )

    if batch_size < 1:
        raise ValueError(
            "Batch size must be at least 1."
        )

    # --------------------------------------------------------
    # Load ModernBERT
    # --------------------------------------------------------

    print("\nLoading ModernBERT...")

    tokenizer, encoder = load_encoder()

    # --------------------------------------------------------
    # Extract sentence embeddings
    # --------------------------------------------------------

    print("\nExtracting sentence embeddings...")

    # Convert sentences into the same embeddings
    # used during training.
    embeddings = embed(
        texts,
        tokenizer,
        encoder,
        batch_size
    )

    # --------------------------------------------------------
    # Load trained SVR pipeline
    # --------------------------------------------------------

    model_path = Path(model_path)

    # Resolve relative model paths from the project root.
    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    # Ensure that the requested model exists.
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained SuperLim model not found: {model_path}\n"
            "Run train_superlim.py before prediction."
        )

    print(f"\nLoading trained model: {model_path.name}")

    # Load the complete StandardScaler + SVR pipeline.
    regressor = joblib.load(model_path)

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print("\nPredicting grammaticality scores...")

    predictions = regressor.predict(
        embeddings
    )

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
    Generate grammaticality predictions from a JSONL file.

    Uses:
        superlim_prediction_loader() for input loading.
        predict_texts() for the actual prediction pipeline.

    This function handles:

        1. Loading and validating input sentences.
        2. Generating predictions.
        3. Converting scores into binary classifications.
        4. Saving predictions as JSONL.

    Parameters:
        input_path:
            JSONL file containing sentence IDs and text.

        output_path:
            Destination for the prediction JSONL file.

        model_path:
            Trained SVR pipeline.

        batch_size:
            Number of sentences processed per batch.
    """

    # --------------------------------------------------------
    # Load input sentences
    # --------------------------------------------------------

    print("\nLoading input data...")

    # Use the shared SuperLim prediction loader.
    rows = superlim_prediction_loader(input_path)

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
    print(f"Predicted correct  : {np.sum(predicted_labels == 'correct')}")
    print(f"Predicted incorrect: {np.sum(predicted_labels == 'incorrect')}")


# ============================================================
# 4. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    # Define command-line arguments.
    parser = argparse.ArgumentParser(
        description="Predict Swedish grammaticality using SuperLim."
    )

    # Input JSONL containing sentence IDs and text.
    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL containing id and text."
    )

    # Destination for generated predictions.
    parser.add_argument(
        "--output",
        default=str(OUTPUT_SCORES),
        help="Output JSONL containing predictions."
    )

    # Allow a custom trained model path.
    parser.add_argument(
        "--model",
        default=str(MODEL),
        help="Path to the trained SuperLim SVR pipeline."
    )

    # Allow the batch size to be adjusted.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Number of sentences processed per batch."
    )

    # Parse arguments.
    args = parser.parse_args()

    # Validate batch size.
    if args.batch_size < 1:
        parser.error(
            "--batch-size must be at least 1."
        )

    # Start prediction.
    predict(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        batch_size=args.batch_size
    )
