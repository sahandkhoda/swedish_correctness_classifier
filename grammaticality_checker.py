
"""
INTERACTIVE SWEDISH GRAMMATICALITY CHECKER

Uses the dataset selected in config/root_config.py.

Dataset selection:

    DATASET = "superlim"

or:

    DATASET = "scala"

The checker automatically imports:

    1. The corresponding dataset-specific configuration.
    2. The corresponding dataset-specific prediction implementation.

The general prediction.py file is not imported because
the checker uses the shared predict_texts() function
from the selected dataset-specific implementation.

Supported datasets:
    - SuperLim
    - ScaLA
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import importlib

from pathlib import Path

import numpy as np

from config.root_config import DATASET

from config.common_config import BATCH_SIZE


# ============================================================
# 2. DATASET IMPLEMENTATION REGISTRY
# ============================================================

DATASET_CONFIGS = {
    "superlim": "config.superlim_config",
    "scala": "config.scala_config"
}

PREDICTION_MODULES = {
    "superlim": "predict_dir.predict_superlim",
    "scala": "predict_dir.predict_scala"
}


# ============================================================
# 3. LOAD DATASET-SPECIFIC IMPLEMENTATION
# ============================================================

def load_dataset_implementation():
    """
    Automatically load the configuration and prediction
    implementation corresponding to root_config.DATASET.

    Returns:
        prediction_module:
            Dataset-specific prediction implementation.

        model_path:
            Path to the selected dataset's trained model.

        score_threshold:
            Classification threshold for the selected dataset.
    """

    # --------------------------------------------------------
    # Normalize dataset selection
    # --------------------------------------------------------

    dataset = DATASET.strip().lower()

    # --------------------------------------------------------
    # Validate dataset selection
    # --------------------------------------------------------

    if dataset not in DATASET_CONFIGS:

        supported = ", ".join(DATASET_CONFIGS.keys())

        raise ValueError(
            f"Unsupported dataset: '{DATASET}'. "
            f"Supported datasets: {supported}"
        )

    # --------------------------------------------------------
    # Import dataset-specific configuration
    # --------------------------------------------------------

    config_module = importlib.import_module(
        DATASET_CONFIGS[dataset]
    )

    # --------------------------------------------------------
    # Import dataset-specific prediction implementation
    # --------------------------------------------------------

    prediction_module = importlib.import_module(
        PREDICTION_MODULES[dataset]
    )

    # --------------------------------------------------------
    # Retrieve dataset-specific settings
    # --------------------------------------------------------

    model_path = config_module.MODEL

    score_threshold = config_module.SCORE_THRESHOLD

    return (
        prediction_module,
        model_path,
        score_threshold
    )


# ============================================================
# 4. INITIALIZE SELECTED DATASET
# ============================================================

(
    prediction_module,
    MODEL,
    SCORE_THRESHOLD
) = load_dataset_implementation()


# Retrieve the shared prediction function.
predict_texts = prediction_module.predict_texts


# ============================================================
# 5. CHECK SENTENCE
# ============================================================

def check_sentence(sentence):
    """
    Predict the grammaticality score of one Swedish sentence.

    Parameters:
        sentence:
            Swedish sentence to evaluate.

    Returns:
        Float containing the predicted grammaticality score
        between 0 and 1.
    """

    # --------------------------------------------------------
    # Validate input sentence
    # --------------------------------------------------------

    if not isinstance(sentence, str) or not sentence.strip():

        raise ValueError(
            "Please enter a valid sentence."
        )

    sentence = sentence.strip()

    # --------------------------------------------------------
    # Generate prediction
    # --------------------------------------------------------

    predictions = predict_texts(
        texts=[sentence],
        model_path=MODEL,
        batch_size=1
    )

    # --------------------------------------------------------
    # Extract grammaticality score
    # --------------------------------------------------------

    if len(predictions) != 1:

        raise ValueError(
            "Expected exactly one prediction."
        )

    score = float(predictions[0])

    # --------------------------------------------------------
    # Validate prediction
    # --------------------------------------------------------

    if not np.isfinite(score):

        raise ValueError(
            "The model returned an invalid grammaticality score."
        )

    return score


# ============================================================
# 6. INTERACTIVE INTERFACE
# ============================================================

def main():

    print("=" * 55)

    print("SWEDISH GRAMMATICALITY CHECKER")

    print("=" * 55)

    print(f"Selected dataset: {DATASET.upper()}")

    print(f"Model: {Path(MODEL).name}")

    print(f"Classification threshold: {SCORE_THRESHOLD}")

    print("=" * 55)

    print("Enter a sentence or type 'exit' to quit.")

    # --------------------------------------------------------
    # Interactive loop
    # --------------------------------------------------------

    while True:

        sentence = input("\nSentence: ").strip()

        # ----------------------------------------------------
        # Exit application
        # ----------------------------------------------------

        if sentence.lower() in ("exit", "quit"):

            print("\nExiting grammaticality checker.")

            break

        # ----------------------------------------------------
        # Ignore empty input
        # ----------------------------------------------------

        if not sentence:

            continue

        # ----------------------------------------------------
        # Generate prediction
        # ----------------------------------------------------

        try:

            score = check_sentence(sentence)

            # ------------------------------------------------
            # Display grammaticality score
            # ------------------------------------------------

            print(
                f"\nGrammaticality score: {score:.4f}"
            )

            print(
                f"Percentage: {score * 100:.2f}%"
            )

            # ------------------------------------------------
            # Display binary classification
            # ------------------------------------------------

            if score >= SCORE_THRESHOLD:

                print("Classification: Correct")

            else:

                print("Classification: Incorrect")

        except Exception as error:

            print(
                f"\nError: {error}"
            )


# ============================================================
# 7. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
