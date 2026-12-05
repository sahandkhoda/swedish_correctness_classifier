
"""
DATA LOADING AND VALIDATION: SCALA

This module handles loading and validating the ScaLA
Swedish grammaticality dataset.

The dataset is provided in Parquet format.

The loader:
    1. Reads the Parquet file.
    2. Validates required fields.
    3. Validates sentences and grammaticality labels.
    4. Converts labels into numerical scores.
    5. Validates corruption metadata.
    6. Calculates dataset statistics.
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path

import pandas as pd


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Map dataset labels to numerical grammaticality scores.
#
# Correct sentence   -> 1.0
# Incorrect sentence -> 0.0
#
# This is a binary scoring approach because the dataset
# does not provide continuous grammaticality scores.

LABEL_TO_SCORE = {
    "incorrect": 0.0,
    "correct": 1.0
}

# Required fields in the ScaLA dataset.
#
# corruption_type is optional because correct sentences
# can have a null corruption type.

REQUIRED_FIELDS = (
    "text",
    "label"
)


# ============================================================
# 3. LOAD DATA: SCALA
# ============================================================

def scala_loader(path, min_examples=10):
    """
    Load and validate a ScaLA Parquet file.

    Expected fields:
        text
        label
        corruption_type (optional)

    Returns:
        List of dictionaries containing:

            text
            label
            score
            corruption_type
    """

    path = Path(path)

    # --------------------------------------------------------
    # Validate file path
    # --------------------------------------------------------

    if not path.is_file():

        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    print(f"\nLoading dataset: {path.name}")

    # --------------------------------------------------------
    # Read Parquet file
    # --------------------------------------------------------

    try:

        dataframe = pd.read_parquet(path)

    except ImportError as error:

        raise ImportError(
            "A Parquet engine is required.\n"
            "Install using: pip install pyarrow"
        ) from error

    except Exception as error:

        raise RuntimeError(
            f"Could not read dataset file: {path}"
        ) from error

    # --------------------------------------------------------
    # Validate required fields
    # --------------------------------------------------------

    missing_fields = [
        field
        for field in REQUIRED_FIELDS
        if field not in dataframe.columns
    ]

    if missing_fields:

        raise ValueError(
            f"Missing required ScaLA fields: {missing_fields}"
        )

    rows = []

    # Track corruption types for dataset analysis.
    corruption_counts = {}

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
        # Validate grammaticality label
        # ----------------------------------------------------

        label = row["label"]

        if not isinstance(label, str):

            raise ValueError(
                f"Invalid label at row {row_number}: {label}"
            )

        # Normalize the label.
        label = label.strip().lower()

        # Check that the label is supported.
        if label not in LABEL_TO_SCORE:

            raise ValueError(
                f"Unknown label '{label}' at row {row_number}."
            )

        # Convert the categorical label into a numerical score.
        score = LABEL_TO_SCORE[label]

        # ----------------------------------------------------
        # Read corruption metadata
        # ----------------------------------------------------

        # Correct sentences can have a null corruption type.
        corruption_type = row.get(
            "corruption_type",
            None
        )

        # Handle missing or empty corruption_type values.
        if pd.isna(corruption_type):

            corruption_type = None

        elif isinstance(corruption_type, str):

            corruption_type = (
                corruption_type.strip() or None
            )

        else:

            raise ValueError(
                f"Invalid corruption_type at row {row_number}."
            )

        # Count corruption types.
        corruption_array = (
            corruption_type
            if corruption_type is not None
            else "None"
        )

        corruption_counts[corruption_array] = (
            corruption_counts.get(corruption_array, 0) + 1
        )

        # ----------------------------------------------------
        # Store normalized representation
        # ----------------------------------------------------

        # Only the text and score will be used by the model.
        # The corruption metadata is retained for analysis.
        rows.append({

            "text": sentence,

            "label": label,

            "score": score,

            "corruption_type": corruption_type

        })

    # --------------------------------------------------------
    # Validate dataset size
    # --------------------------------------------------------

    if not rows:

        raise ValueError(
            f"No valid examples found in {path}."
        )

    if len(rows) < min_examples:

        raise ValueError(
            f"Only {len(rows)} valid examples were found. "
            f"At least {min_examples} examples are required."
        )

    # --------------------------------------------------------
    # Dataset statistics
    # --------------------------------------------------------

    correct_count = sum(
        row["label"] == "correct"
        for row in rows
    )

    incorrect_count = sum(
        row["label"] == "incorrect"
        for row in rows
    )

    print(f"Loaded examples: {len(rows)}")
    print(f"Correct: {correct_count}")
    print(f"Incorrect: {incorrect_count}")

    print("\nCorruption distribution:")

    for corruption, count in sorted(
        corruption_counts.items()
    ):

        percentage = count / len(rows) * 100

        print(
            f"  {corruption}: {count} "
            f"({percentage:.2f}%)"
        )

    return rows
