
"""
SWEDISH GRAMMATICALITY PREDICTION - SCALA

Prediction pipeline:

    1. Load ScaLA Parquet input.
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
import json

from pathlib import Path

import numpy as np
import pandas as pd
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
# 3. LOAD INPUT DATA
# ============================================================

def load_input(path):
    """
    Read and validate a ScaLA Parquet input file.

    Required:
        text

    Optional:
        id

    If no ID exists, sequential IDs are generated.
    """

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    # --------------------------------------------------------
    # Validate file format
    # --------------------------------------------------------

    if path.suffix.lower() != ".parquet":

        raise ValueError(
            "ScaLA prediction input must be a Parquet file."
        )

    # --------------------------------------------------------
    # Read Parquet file
    # --------------------------------------------------------

    try:

        dataframe = pd.read_parquet(path)

    except ImportError as error:

        raise ImportError(
            "A Parquet engine is required.\n"
            "Install it using: pip install pyarrow"
        ) from error

    except Exception as error:

        raise RuntimeError(
            f"Could not read Parquet input file: {path}"
        ) from error

    # --------------------------------------------------------
    # Validate required columns
    # --------------------------------------------------------

    if "text" not in dataframe.columns:

        raise ValueError(
            "Missing required 'text' column.\n"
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

        sentence = row["text"]

        if (
            not isinstance(sentence, str)
            or not sentence.strip()
        ):

            raise ValueError(
                f"Invalid or empty sentence at row {row_number}."
            )

        sentence = sentence.strip()

        # ----------------------------------------------------
        # Read or generate ID
        # ----------------------------------------------------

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

        if identifier in identifiers:

            raise ValueError(
                f"Duplicate ID at row {row_number}: {identifier}"
            )

        identifiers.add(identifier)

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

    Saves:
        id
        score
        predicted_label
    """

    # --------------------------------------------------------
    # Load input
    # --------------------------------------------------------

    print("\nLoading input data...")

    rows = load_input(input_path)

    texts = [
        row["text"] for row in rows
    ]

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

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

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
    print(f"Predicted correct:   {np.sum(predicted_labels == 'correct')}")
    print(f"Predicted incorrect: {np.sum(predicted_labels == 'incorrect')}")


# ============================================================
# 5. COMMAND-LINE INTERFACE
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
