
# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import numpy as np          # numerical operations and array handling

from scipy.stats import spearmanr   # spearman rank correlation evaluation

from sklearn.metrics import (   # metrics for model evaluation
    mean_absolute_error,        # mean absolute error
    mean_squared_error,         # mean squared error
    roc_auc_score,              # roc area under the curve
    accuracy_score,             # classification accuracy
    fbeta_score                 # F-beta score
)


# ============================================================
# 2. CALCULATE EVALUATION METRICS
# ============================================================

def calculate_metrics(
    y_true,
    predictions,
    score_threshold=0.5,
    beta=0.5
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

        F0.5:
            F-beta score with beta=0.5, giving more weight
            to precision than recall.

        Krippendorff's Alpha:
            Agreement between reference and predicted labels.

    Parameters:
        y_true:
            Reference grammaticality scores.

        predictions:
            Predicted grammaticality scores.

        score_threshold:
            Threshold used to convert scores into binary labels.

        beta:
            Beta parameter for the F-beta score.
    """

    y_true = np.asarray(
        y_true,
        dtype=float
    )

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    # --------------------------------------------------------
    # Validate inputs
    # --------------------------------------------------------

    if len(y_true) != len(predictions):
        raise ValueError(
            "Reference and prediction lengths do not match."
        )

    if len(y_true) == 0:
        raise ValueError("Cannot evaluate an empty dataset.")

    if not np.all(np.isfinite(y_true)):
        raise ValueError("Reference scores contain invalid values.")

    if not np.all(np.isfinite(predictions)):
        raise ValueError("Predictions contain invalid values.")

    # Keep predicted grammaticality scores within [0, 1].
    predictions = np.clip(
        predictions,
        0.0,
        1.0
    )

    # --------------------------------------------------------
    # Convert scores into binary labels
    # --------------------------------------------------------

    reference_labels = (
        y_true >= score_threshold
    ).astype(int)

    predicted_labels = (
        predictions >= score_threshold
    ).astype(int)

    # --------------------------------------------------------
    # Ranking metrics
    # --------------------------------------------------------

    spearman = spearmanr(
        y_true,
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

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            predictions
        )
    )

    # --------------------------------------------------------
    # Classification and agreement metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        reference_labels,
        predicted_labels
    )

    f05 = fbeta_score(
        reference_labels,
        predicted_labels,
        beta=beta,
        zero_division=0
    )

    alpha = calculate_krippendorff_alpha(
        reference_labels,
        predicted_labels
    )

    # --------------------------------------------------------
    # All metrics
    # --------------------------------------------------------

    return {
        "spearman": spearman,
        "roc_auc": roc_auc,
        "mae": mae,
        "rmse": rmse,
        "accuracy": accuracy,
        "f0.5": f05,
        "krippendorff_alpha": alpha
    }


# ============================================================
# 3. KRIPPENDORFF'S ALPHA
# ============================================================

def calculate_krippendorff_alpha(reference, predicted):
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
    """

    reference = np.asarray(
        reference,
        dtype=int
    )

    predicted = np.asarray(
        predicted,
        dtype=int
    )

    if len(reference) != len(predicted):
        raise ValueError(
            "Reference and prediction lengths do not match."
        )

    if len(reference) < 2:
        return float("nan")

    # --------------------------------------------------------
    # Observed disagreement
    # --------------------------------------------------------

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

    categories, counts = np.unique(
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

    if expected_disagreement == 0:
        return float("nan")

    return (
        1.0 -
        observed_disagreement / expected_disagreement
    )
