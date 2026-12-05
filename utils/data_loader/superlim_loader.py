"""
DATA LOADING AND VALIDATION: SUPERLIM

This module handles loading and validating the
Dalaj-GED-SuperLim Swedish grammaticality dataset.

The dataset is provided in JSONL format.

The loader:
    1. Reads the JSONL file.
    2. Validates required fields.
    3. Validates sentences and grammaticality labels.
    4. Converts labels into numerical scores.
    5. Validates optional metadata.
    6. Calculates dataset statistics.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path    # file and directory path handling
import json                 # JSONL file reading


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Dataset labels mapped to numerical grammaticality scores.
#   correct sentence   ==> label=correct   ==> score=1.0.
#   incorrect sentence ==> label=incorrect ==> score=0.0.
#
# This is a binary scoring approach because the dataset does
# not provide continuous grammaticality scores.

LABEL_TO_SCORE = {
    "incorrect": 0.0,
    "correct": 1.0
}

# These are the fields required to load the SuperLim dataset.
# meta is intentionally NOT required because
# it is optional and is not used as a model input.

REQUIRED_FIELDS = ("sentence", "label")


# ============================================================
# 3. LOAD DATA: SUPERLIM
# ============================================================

def superlim_loader(path, min_examples=10):
    """
    Load and validate a Dalaj-GED-SuperLim JSONL file.

    Expected fields:
        sentence
        label
        meta (optional)

    Returns:
        List of dictionaries containing:
            text
            label
            score
            meta
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    print(f"\nLoading dataset: {path.name}")

    rows = []

    # --------------------------------------------------------
    # Read JSONL file
    # --------------------------------------------------------

    with open(path, "r", encoding="utf-8") as file:

        # Validate each row (example).
        for line_number, line in enumerate(file, start=1):

            # Remove leading and trailing whitespaces.
            if not line.strip():
                continue

            try:
                row = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}."
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object at line {line_number}."
                )

            # ------------------------------------------------
            # Validate required fields
            # ------------------------------------------------

            missing_fields = [
                field
                for field in REQUIRED_FIELDS
                if field not in row
            ]

            if missing_fields:
                raise ValueError(
                    f"Missing required SuperLim fields: "
                    f"{missing_fields} at line {line_number}."
                )

            # ------------------------------------------------
            # Validate sentence
            # ------------------------------------------------

            sentence = row.get("sentence")

            if not isinstance(sentence, str) or not sentence.strip():
                raise ValueError(
                    f"Invalid sentence at line {line_number}."
                )

            # Remove leading and trailing whitespaces.
            sentence = sentence.strip()

            # ------------------------------------------------
            # Validate grammaticality label
            # ------------------------------------------------

            label = row.get("label")

            if not isinstance(label, str):
                raise ValueError(
                    f"Invalid label at line {line_number}."
                )

            # Remove leading and trailing whitespaces.
            # Convert to lowercase for consistency.
            label = label.strip().lower()

            # Check that the label is one of the expected values.
            if label not in LABEL_TO_SCORE:
                raise ValueError(
                    f"Unknown label '{label}' at line {line_number}."
                )

            score = LABEL_TO_SCORE[label]

            # ------------------------------------------------
            # Read optional metadata
            # ------------------------------------------------

            # Metadata is optional for the model.
            # It contains error annotations and learner information.

            meta = row.get("meta", {})

            if meta is None:
                meta = {}

            if not isinstance(meta, dict):
                raise ValueError(
                    f"Invalid metadata at line {line_number}."
                )

            # ------------------------------------------------
            # Store normalized representation
            # ------------------------------------------------

            rows.append({
                "text": sentence,
                "label": label,
                "score": score,
                "meta": meta
            })

    # --------------------------------------------------------
    # Validate dataset size
    # --------------------------------------------------------

    if not rows:
        raise ValueError(
            f"No valid examples found in {path}."
        )

    # Ensure that the dataset contains enough examples.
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

    return rows
