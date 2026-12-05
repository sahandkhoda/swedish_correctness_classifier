
"""
EVALUATION METRICS

This module contains shared functions for calculating
grammaticality prediction performance.

It is imported by both:
    - train_scala.py
    - evaluate_scala.py

All metrics are calculated in one central location.
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import numpy as np

from scipy.stats import spearmanr

from sklearn.metrics import (
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    fbeta_score
)


# ============================================================
# 2. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(
    predictions,
    y,
    score_threshold=0.5,
    beta=1.0
):
    """
    Calculate all evaluation metrics.

    Ranking metrics:
        Spearman:
            Ranking correlation between predicted and
            reference grammaticality scores.

        ROC-AUC:
            Ability to distinguish correct and incorrect
            sentences.

    Regression metrics:
        MAE:
            Mean absolute prediction error.

        RMSE:
            Root mean squared prediction error.

    Classification and agreement metrics:
        Accuracy:
            Percentage of correctly classified sentences.

        F-beta:
            Weighted balance between precision and recall.

        Krippendorff's Alpha:
            Agreement between reference and predicted labels.

    Parameters:
        predictions:
            Predicted grammaticality scores.

        y:
            Reference grammaticality scores.

        score_threshold:
            Threshold used to convert scores into binary labels.

        beta:
            Beta parameter for the F-beta score.

    Returns:
        Dictionary containing all seven evaluation metrics.
    """

    # --------------------------------------------------------
    # Convert inputs to NumPy arrays
    # --------------------------------------------------------

    y = np.asarray(
        y,
        dtype=float
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    # --------------------------------------------------------
    # Validate inputs
    # --------------------------------------------------------

    if len(y) != len(predictions):

        raise ValueError(
            "Reference and prediction lengths do not match."
        )

    if len(y) == 0:

        raise ValueError(
            "Cannot evaluate an empty dataset."
        )

    if not np.all(np.isfinite(y)):

        raise ValueError(
            "Reference scores contain invalid values."
        )

    if not np.all(np.isfinite(predictions)):

        raise ValueError(
            "Predictions contain invalid values."
        )

    if beta <= 0:

        raise ValueError(
            "Beta must be greater than zero."
        )

    # Keep predicted grammaticality scores within [0, 1].
    predictions = np.clip(
        predictions,
        0.0,
        1.0
    )

    # --------------------------------------------------------
    # Convert scores into binary labels
    # --------------------------------------------------------

    # A score equal to or above the threshold is correct.
    reference_labels = (
        y >= score_threshold
    ).astype(int)

    predicted_labels = (
        predictions >= score_threshold
    ).astype(int)

    # --------------------------------------------------------
    # Ranking metrics
    # --------------------------------------------------------

    # Spearman measures the rank correlation between
    # reference scores and predicted scores.
    spearman = spearmanr(
        y,
        predictions
    ).statistic

    # ROC-AUC requires both correct and incorrect examples.
    if len(np.unique(reference_labels)) == 2:

        roc_auc = roc_auc_score(
            reference_labels,
            predictions
        )

    else:

        roc_auc = float("nan")

    # --------------------------------------------------------
    # Regression metrics
    # --------------------------------------------------------

    # Mean absolute error.
    mae = mean_absolute_error(
        y,
        predictions
    )

    # Root mean squared error.
    rmse = np.sqrt(
        mean_squared_error(
            y,
            predictions
        )
    )

    # --------------------------------------------------------
    # Classification metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        reference_labels,
        predicted_labels
    )

    # F-beta combines precision and recall.
    fbeta = fbeta_score(
        reference_labels,
        predicted_labels,
        beta=beta,
        zero_division=0
    )

    # Agreement between reference and predicted labels.
    alpha = calculate_krippendorff_alpha(
        reference_labels,
        predicted_labels
    )

    # --------------------------------------------------------
    # Return all metrics
    # --------------------------------------------------------

    # Keep the requested output order.
    return {

        "spearman": spearman,

        "roc_auc": roc_auc,

        "mae": mae,

        "rmse": rmse,

        "accuracy": accuracy,

        "fbeta": fbeta,

        "krippendorff_alpha": alpha

    }


# ============================================================
# 3. KRIPPENDORFF'S ALPHA
# ============================================================

def calculate_krippendorff_alpha(
    reference,
    predicted
):
    """
    Calculate nominal Krippendorff's Alpha.

    Measures the agreement between reference labels
    and predicted labels.

    Both inputs must contain categorical binary labels.

    Parameters:
        reference:
            Reference categorical labels.

        predicted:
            Predicted categorical labels.

    Returns:
        Krippendorff's Alpha.
    """

    reference = np.asarray(
        reference,
        dtype=int
    )

    predicted = np.asarray(
        predicted,
        dtype=int
    )

    # --------------------------------------------------------
    # Validate inputs
    # --------------------------------------------------------

    if len(reference) != len(predicted):

        raise ValueError(
            "Reference and prediction lengths do not match."
        )

    if len(reference) < 2:

        return float("nan")

    # --------------------------------------------------------
    # Observed disagreement
    # --------------------------------------------------------

    # Calculate the proportion of disagreements between
    # the reference and predicted annotations.
    observed_disagreement = np.mean(
        reference != predicted
    )

    # --------------------------------------------------------
    # Pool both sets of annotations
    # --------------------------------------------------------

    combined = np.concatenate([
        reference,
        predicted
    ])

    _, counts = np.unique(
        combined,
        return_counts=True
    )

    total = len(combined)

    # --------------------------------------------------------
    # Expected disagreement by chance
    # --------------------------------------------------------

    expected_disagreement = sum(
        count * (total - count)
        for count in counts
    ) / (total * (total - 1))

    # If there is no expected disagreement,
    # alpha is undefined.
    if expected_disagreement == 0:

        return float("nan")

    # --------------------------------------------------------
    # Calculate Krippendorff's Alpha
    # --------------------------------------------------------

    return (
        1.0 -
        observed_disagreement / expected_disagreement
    )
