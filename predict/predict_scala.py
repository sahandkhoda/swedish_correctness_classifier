
"""
SWEDISH GRAMMATICALITY PREDICTION - SCALA

Prediction pipeline:

    1. Load the ScaLA input Parquet file.
    2. Validate sentence text and optional IDs.
    3. Load ModernBERT.
    4. Extract sentence embeddings.
    5. Load the trained SVR pipeline.
    6. Generate grammaticality scores.
    7. Convert scores into binary classifications.
    8. Save predictions as JSONL.

Input:
    Parquet (.parquet)

Expected input fields:
    text (required)
    id (optional)

Output:
    JSONL (.jsonl)

The prediction pipeline is shared with evaluate_scala.py
through predict_texts().
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import argparse
import json

from config.common_config import (
    ROOT_DIR,
    BATCH_SIZE,
    MIN_SCORE,
    MAX_SCORE
)

from config.scala_config import (
    MODEL,
    OUTPUT_SCORES,
    SCORE_THRESHOLD
)

# Shared encoder functionality.
from utils.encoder import (
    load_encoder,
    embed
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
            f"Trained ScaLA model not found: {model_path}\n"
            "Run train_scala.py before prediction."
        )

    print(
        f"\nLoading trained model: {model_path.name}"
    )

    # Load the complete StandardScaler + SVR pipeline.
    regressor = joblib.load(model_path)

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print("\nPredicting grammaticality scores...")

    predictions = regressor.predict(embeddings)

    # --------------------------------------------------------
    # Clip prediction scores
    # --------------------------------------------------------

    # SVR is a regression model and can produce predictions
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
# 3. LOAD INPUT DATA
# ============================================================

def load_input(path):
    """
    Read and validate a Parquet input file.

    Expected format:

        text
        id (optional)

    Required fields:
        text

    Optional fields:
        id

    Labels and corruption metadata are not required
    because this function is used for prediction.

    If no ID column exists, IDs are generated automatically.

    Returns:
        List of validated input dictionaries.
    """

    path = Path(path)

    # Ensure that the specified input file exists.
    if not path.is_file():

        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    # --------------------------------------------------------
    # Validate file format
    # --------------------------------------------------------

    if path.suffix.lower() != ".parquet":

        raise ValueError(
            "ScaLA prediction input must be a Parquet file "
            "(.parquet)."
        )

    # --------------------------------------------------------
    # Read Parquet file
    # --------------------------------------------------------

    try:

        dataframe = pd.read_parquet(path)

    except ImportError as error:

        raise ImportError(
            "A Parquet engine is required to read the dataset.\n"
            "Install using: pip install pyarrow"
        ) from error

    except Exception as error:

        raise RuntimeError(
            f"Could not read Parquet input file: {path}"
        ) from error

    # --------------------------------------------------------
    # Validate required fields
    # --------------------------------------------------------

    if "text" not in dataframe.columns:

        raise ValueError(
            "Missing required 'text' column in Parquet file.\n"
            f"Available columns: {dataframe.columns.tolist()}"
        )

    rows = []

    identifiers = set()

    # --------------------------------------------------------
    # Validate individual examples
    # --------------------------------------------------------

    for row_number, (_, row) in enumerate(
        dataframe.iterrows(),
        start=1
    ):

        # ----------------------------------------------------
        # Validate sentence
        # ----------------------------------------------------

        sentence = row["text"]

        if (
            not isinstance(sentence, str)
            or not sentence.strip()
        ):

            raise ValueError(
                f"Invalid or empty sentence at row {row_number}."
            )

        # Remove leading and trailing whitespace.
        sentence = sentence.strip()

        # ----------------------------------------------------
        # Read or generate ID
        # ----------------------------------------------------

        # Preserve the original ID if the dataset contains one.
        # Otherwise, generate a sequential ID.
        if "id" in dataframe.columns:

            original_id = row["id"]

            if pd.isna(original_id):

                raise ValueError(
                    f"Missing ID at row {row_number}."
                )

            identifier = str(original_id)

        else:

            identifier = str(row_number)

        # ----------------------------------------------------
        # Validate ID
        # ----------------------------------------------------

        if not identifier.strip():

            raise ValueError(
                f"Invalid ID at row {row_number}."
            )

        # Prevent duplicate IDs.
        if identifier in identifiers:

            raise ValueError(
                f"Duplicate ID at row {row_number}: "
                f"{identifier}"
            )

        identifiers.add(identifier)

        # ----------------------------------------------------
        # Store validated record
        # ----------------------------------------------------

        rows.append({

            "id": identifier,

            "text": sentence

        })

    # --------------------------------------------------------
    # Validate dataset
    # --------------------------------------------------------

    if not rows:

        raise ValueError(
            "The input Parquet file contains no valid sentences."
        )

    print(f"\nLoaded examples: {len(rows)}")

    return rows


# ============================================================
# 4. STANDALONE PREDICTION FUNCTION
# ============================================================

def predict(
    input_path,
    output_path=OUTPUT_SCORES,
    model_path=MODEL,
    batch_size=BATCH_SIZE
):
    """
    Generate grammaticality predictions from a Parquet file.

    Uses predict_texts() for the actual prediction pipeline.

    This function handles:

        1. Loading and validating input sentences.
        2. Generating predictions.
        3. Converting scores into binary classifications.
        4. Saving predictions as JSONL.

    Parameters:
        input_path:
            Parquet file containing sentence text and optional IDs.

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

    rows = load_input(input_path)

    # Extract sentences while preserving their original order.
    texts = [
        row["text"]
        for row in rows
    ]

    print(f"Loaded sentences: {len(texts)}")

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

    print("\nPrediction completed.")
    print(f"Predictions saved to: {output_path}")
    print(f"Number of predictions: {len(predictions)}")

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
# 5. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    # Define command-line arguments.
    parser = argparse.ArgumentParser(
        description="Predict Swedish grammaticality using ScaLA."
    )

    # Input Parquet file containing sentence text and optional IDs.
    parser.add_argument(
        "--input",
        required=True,
        help="Input Parquet file containing text and optional id."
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
        default=str(MODEL),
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
