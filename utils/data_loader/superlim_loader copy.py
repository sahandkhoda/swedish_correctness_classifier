
"""
DATA LOADING AND VALIDATION: SUPERLIM

Loads and validates the Dalaj-GED-SuperLim dataset.

The original dataset is provided in JSONL format.

Expected original fields:
    sentence:
        Swedish sentence.

    label:
        correct / incorrect.

    meta:
        Optional annotation metadata.

The loader converts the original dataset representation
into a standardized internal representation.

Returned fields:
    text:
        Sentence text.

    label:
        Normalized grammaticality label.

    score:
        Numerical grammaticality score.

    meta:
        Original metadata, retained for analysis.

Metadata is never used as a model input.
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import json

from pathlib import Path


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Convert categorical labels into numerical scores.
LABEL_TO_SCORE = {
    "incorrect": 0.0,
    "correct": 1.0
}

# Required fields in the original SuperLim dataset.
# meta is intentionally optional because it can be null.
REQUIRED_FIELDS = (
    "sentence",
    "label"
)


# ============================================================
# 3. LOAD AND VALIDATE SUPERLIM DATA
# ============================================================

def superlim_loader(path, min_examples=2):
    """
    Load and validate a Dalaj-GED-SuperLim JSONL file.

    Parameters:
        path:
            Path to the SuperLim JSONL file.

        min_examples:
            Minimum number of valid examples required.

    Returns:
        List of dictionaries containing:

            text
            label
            score
            meta

    The original field 'sentence' is renamed to 'text'
    to maintain consistency with the ScaLA pipeline.
    """

    path = Path(path)

    # --------------------------------------------------------
    # Validate file path
    # --------------------------------------------------------

    if not path.is_file():

        raise FileNotFoundError(
            f"SuperLim dataset not found: {path}"
        )

    print(
        f"\nLoading dataset: {path.name}"
    )

    rows = []

    # --------------------------------------------------------
    # Read JSONL dataset
    # --------------------------------------------------------

    # JSONL contains one independent JSON object per line.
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

            # ------------------------------------------------
            # Parse JSON
            # ------------------------------------------------

            try:

                row = json.loads(line)

            except json.JSONDecodeError as error:

                raise ValueError(
                    f"Invalid JSON at line {line_number} "
                    f"in {path.name}."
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
                    f"Missing fields {missing_fields} "
                    f"at line {line_number}."
                )

            # ------------------------------------------------
            # Validate sentence
            # ------------------------------------------------

            sentence = row["sentence"]

            if (
                not isinstance(sentence, str)
                or not sentence.strip()
            ):

                raise ValueError(
                    f"Invalid sentence at line {line_number}."
                )

            # Normalize whitespace around the sentence.
            sentence = sentence.strip()

            # ------------------------------------------------
            # Validate grammaticality label
            # ------------------------------------------------

            label = row["label"]

            if not isinstance(label, str):

                raise ValueError(
                    f"Invalid label at line {line_number}."
                )

            # Normalize labels.
            label = label.strip().lower()

            if label not in LABEL_TO_SCORE:

                raise ValueError(
                    f"Unknown label '{label}' "
                    f"at line {line_number}."
                )

            # Convert the categorical label into a numerical score.
            score = LABEL_TO_SCORE[label]

            # ------------------------------------------------
            # Read optional metadata
            # ------------------------------------------------

            # Metadata is retained for analysis but is not
            # passed to ModernBERT or SVR.
            meta = row.get("meta", None)

            # ------------------------------------------------
            # Store standardized representation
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

    if len(rows) < min_examples:

        raise ValueError(
            f"Only {len(rows)} valid examples were found. "
            f"At least {min_examples} are required."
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

    print(
        f"Loaded examples: {len(rows)}"
    )

    print(
        f"Correct: {correct_count}"
    )

    print(
        f"Incorrect: {incorrect_count}"
    )

    return rows
