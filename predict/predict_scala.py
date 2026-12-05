"""
SWEDISH GRAMMATICALITY PREDICTION - SCALA

Loads a trained SVR model and predicts grammaticality
scores for Swedish sentences.

Prediction pipeline:

    1. Load the pretrained ModernBERT encoder.
    2. Extract sentence embeddings.
    3. Load the trained ScaLA SVR pipeline.
    4. Predict continuous grammaticality scores.
    5. Clip scores to the range [0, 1].

Standalone prediction:

    1. Read sentences from a JSONL file.
    2. Generate predictions using predict_texts().
    3. Convert scores into binary predictions.
    4. Save predictions as JSONL.

The predict_texts() function is shared with evaluate_scala.py.

This ensures that standalone prediction and evaluation
use exactly the same prediction implementation.

Score interpretation:
    0.0 = Incorrect
    1.0 = Correct

Classification threshold:
    Score >= 0.5 = Correct
    Score <  0.5 = Incorrect

The corruption_type field is not required during prediction.
It is dataset metadata, not a model feature.
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path

import numpy as np
import json
import argparse
import joblib

# Shared configuration.
from utils.config import (
    ROOT_DIR,
    OUTPUT_MODEL,
    OUTPUT_SCORES,
    BATCH_SIZE,
    MIN_SCORE,
    MAX_SCORE,
    SCORE_THRESHOLD
)

# Shared encoder functionality.
from utils.encoder import (
    load_encoder,
    embed
)


# ============================================================
# 2. DEFAULT MODEL PATH
# ============================================================

# The default SVR model produced by train_scala.py.
DEFAULT_MODEL = OUTPUT_MODEL


# ============================================================
# 3. SHARED PREDICTION FUNCTION
# ============================================================

def predict_texts(
    texts,
    model_path=DEFAULT_MODEL,
    batch_size=BATCH_SIZE
):
    """
    Generate grammaticality scores directly from sentences.

    This is the shared prediction pipeline.

    It is used by:
        - predict()
        - evaluate_scala.py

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
            Path to the trained SVR pipeline.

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

    print(
        "\nLoading ModernBERT..."
    )

    tokenizer, encoder = load_encoder()

    # --------------------------------------------------------
    # Extract sentence embeddings
    # --------------------------------------------------------

    print(
        "\nExtracting sentence embeddings..."
    )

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
            f"Trained model not found: {model_path}\n"
            "Run train_scala.py before prediction."
        )

    print(
        f"\nLoading trained model: {model_path.name}"
    )

    # Load the complete pipeline.
    # This includes StandardScaler and SVR.
    regressor = joblib.load(
        model_path
    )

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print(
        "\nPredicting grammaticality scores..."
    )

    predictions = regressor.predict(
        embeddings
    )

    # --------------------------------------------------------
    # Clip predictions
    # --------------------------------------------------------

    # SVR is a regression model and can produce values
    # outside the intended grammaticality score range.
    #
    # Restrict all predictions to [0, 1].
    predictions = np.clip(
        predictions,
        MIN_SCORE,
        MAX_SCORE
    )

    return predictions


# ============================================================
# 4. LOAD INPUT DATA
# ============================================================

def load_input(path):
    """
    Read and validate a JSONL input file.

    Expected format:

        {"id": 1, "text": "Swedish sentence."}

    Returns:
        List of validated input dictionaries.
    """

    path = Path(path)

    # Ensure that the specified input file exists.
    if not path.is_file():

        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    rows = []

    identifiers = set()

    # --------------------------------------------------------
    # Read JSONL file
    # --------------------------------------------------------

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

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

            # Every record must have an identifier.
            if (
                not isinstance(row, dict)
                or "id" not in row
            ):

                raise ValueError(
                    f"Missing or invalid 'id' at line {line_number}."
                )

            # Ensure that the sentence is represented as a string.
            if not isinstance(
                row.get("text"),
                str
            ):

                raise ValueError(
                    f"Missing or invalid 'text' at line {line_number}."
                )

            # Remove leading and trailing whitespace.
            text = row["text"].strip()

            if not text:

                raise ValueError(
                    f"Empty sentence at line {line_number}."
                )

            # Convert IDs to strings for consistent matching.
            identifier = str(
                row["id"]
            )

            # Prevent duplicate IDs.
            if identifier in identifiers:

                raise ValueError(
                    f"Duplicate ID at line {line_number}: "
                    f"{identifier}"
                )

            identifiers.add(identifier)

            # Store only the ID and validated sentence.
            rows.append({

                "id": identifier,

                "text": text

            })

    # --------------------------------------------------------
    # Validate dataset
    # --------------------------------------------------------

    if not rows:

        raise ValueError(
            "The input file contains no valid sentences."
        )

    return rows


# ============================================================
# 5. STANDALONE PREDICTION FUNCTION
# ============================================================

def predict(
    input_path,
    output_path,
    model_path=DEFAULT_MODEL,
    batch_size=BATCH_SIZE
):
    """
    Generate grammaticality predictions from a JSONL file.

    Uses predict_texts() for the actual prediction pipeline.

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

    print(
        "\nLoading input data..."
    )

    rows = load_input(
        input_path
    )

    # Extract sentences while preserving their original order.
    texts = [
        row["text"]
        for row in rows
    ]

    print(
        f"Loaded sentences: {len(texts)}"
    )

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    # Reuse the shared prediction function.
    predictions = predict_texts(
        texts,
        model_path,
        batch_size
    )

    # --------------------------------------------------------
    # Convert scores into binary classifications
    # --------------------------------------------------------

    # Apply the same threshold used during evaluation.
    predicted_labels = np.where(
        predictions >= SCORE_THRESHOLD,
        "correct",
        "incorrect"
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    output_path = Path(output_path)

    # Create the output directory if it does not exist.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write one prediction record per line in JSONL format.
    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        # Preserve the original IDs when pairing sentences
        # with their corresponding predictions.
        for row, score, label in zip(
            rows,
            predictions,
            predicted_labels
        ):

            result = {

                "id": row["id"],

                "score": float(score),

                "predicted_label": str(label)

            }

            # Convert the prediction into a JSON-compatible record.
            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print(
        "\nPrediction completed."
    )

    print(
        f"Predictions saved to: {output_path}"
    )

    print(
        f"Number of predictions: {len(predictions)}"
    )

    # Display the predicted class distribution.
    print(
        f"Predicted correct: "
        f"{np.sum(predicted_labels == 'correct')}"
    )

    print(
        f"Predicted incorrect: "
        f"{np.sum(predicted_labels == 'incorrect')}"
    )


# ============================================================
# 6. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    # Define command-line arguments.
    parser = argparse.ArgumentParser(
        description="Predict Swedish grammaticality using ScaLA."
    )

    # Input JSONL file containing sentence IDs and text.
    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL file containing id and text."
    )

    # Destination for generated predictions.
    parser.add_argument(
        "--output",
        default=str(OUTPUT_SCORES),
        help="Output JSONL file containing predictions."
    )

    # Allow a custom trained model path.
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the trained ScaLA SVR pipeline."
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
