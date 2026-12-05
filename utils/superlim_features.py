
"""
AUXILIARY SUPERVISION FEATURES FOR SUPERLIM

The original SuperLim annotations contain error categories and character
spans. These annotations are useful training targets, but they are not
available for arbitrary unseen sentences.

This module trains auxiliary models to predict those annotations from
ModernBERT sentence embeddings.

The final grammaticality model receives only:

    1. ModernBERT sentence embeddings.
    2. Predicted error-category probabilities.
    3. Predicted normalized error-span positions.

During training, auxiliary predictions are generated using
out-of-fold cross-validation to prevent annotation leakage.
"""

import numpy as np

from sklearn.linear_model import (
    LogisticRegression,
    Ridge
)

from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputClassifier


# ============================================================
# 1. FEATURE CONFIGURATION
# ============================================================

# Main error categories used in the SuperLim dataset.
#
# Other extremely rare values are excluded to avoid unstable
# auxiliary classifiers.

ERROR_LABELS = (
    "L",
    "M",
    "O",
    "P",
    "S"
)

ERROR_TYPE_FEATURE_COUNT = len(ERROR_LABELS)

# Three numerical features:
#
# 1. Predicted normalized start position.
# 2. Predicted normalized stop position.
# 3. Predicted normalized error-span width.

ERROR_SPAN_FEATURE_COUNT = 3

AUXILIARY_FEATURE_COUNT = (
    ERROR_TYPE_FEATURE_COUNT
    + ERROR_SPAN_FEATURE_COUNT
)


# ============================================================
# 2. AUXILIARY FEATURE CLASS
# ============================================================

class SuperLimAuxiliaryFeatures:
    """
    Predict grammatical error annotations from sentence embeddings.

    Two auxiliary tasks are implemented:

        1. Multi-label grammatical error classification.
        2. Error-span position regression.

    The resulting predictions are additional features for
    the final grammaticality regression model.
    """

    def __init__(
        self,
        n_splits=5,
        random_state=42
    ):

        self.n_splits = n_splits

        self.random_state = random_state

        self.error_type_model = None

        self.error_span_model = None


    # ========================================================
    # 3. EXTRACT METADATA
    # ========================================================

    @staticmethod
    def _metadata(row):
        """
        Safely retrieve the metadata dictionary.

        Some records may contain missing metadata.
        """

        meta = row.get("meta")

        if isinstance(meta, dict):
            return meta

        return {}


    # ========================================================
    # 4. ERROR CATEGORY TARGETS
    # ========================================================

    @classmethod
    def _error_type_targets(cls, rows):
        """
        Convert error_label into a multi-label binary matrix.

        Example:

            error_label = "L, M"

            L -> 1
            M -> 1
            O -> 0
            P -> 0
            S -> 0

        Correct sentences normally receive all-zero targets.

        These are auxiliary training targets, not direct
        grammaticality model inputs.
        """

        targets = np.zeros(
            (
                len(rows),
                ERROR_TYPE_FEATURE_COUNT
            ),
            dtype=np.int32
        )

        label_to_index = {
            label: index
            for index, label in enumerate(ERROR_LABELS)
        }

        for row_index, row in enumerate(rows):

            meta = cls._metadata(row)

            value = meta.get("error_label")

            if not isinstance(value, str):
                continue

            for label in value.split(","):

                label = label.strip()

                if label in label_to_index:

                    targets[
                        row_index,
                        label_to_index[label]
                    ] = 1

        return targets


    # ========================================================
    # 5. ERROR SPAN TARGETS
    # ========================================================

    @classmethod
    def _error_span_targets(cls, rows):
        """
        Convert character offsets into normalized positions.

        Original representation:

            start = 10
            stop = 15

        Sentence length = 100

        Normalized representation:

            start = 0.10
            stop = 0.15

        Normalization allows the model to work with sentences
        of different lengths.
        """

        targets = np.zeros(
            (len(rows), 2),
            dtype=np.float32
        )

        valid = np.zeros(
            len(rows),
            dtype=bool
        )

        for row_index, row in enumerate(rows):

            meta = cls._metadata(row)

            span = meta.get("error_span")

            sentence = row.get("text", "")

            if (
                not isinstance(span, dict)
                or not isinstance(sentence, str)
            ):
                continue

            start = span.get("start")

            stop = span.get("stop")

            # Validate the character positions.
            if (
                not isinstance(start, (int, float))
                or not isinstance(stop, (int, float))
                or len(sentence) == 0
                or start < 0
                or stop <= start
                or stop > len(sentence)
            ):
                continue

            # Normalize character positions.
            targets[row_index, 0] = (
                float(start) / len(sentence)
            )

            targets[row_index, 1] = (
                float(stop) / len(sentence)
            )

            valid[row_index] = True

        return targets, valid


    # ========================================================
    # 6. BUILD ERROR CATEGORY MODEL
    # ========================================================

    @staticmethod
    def _build_error_type_model(random_state):
        """
        Create a multi-output logistic regression model.

        Each error category is treated as an independent
        binary classification problem.

        Class balancing helps with less frequent categories.
        """

        return MultiOutputClassifier(

            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=random_state
            )

        )


    # ========================================================
    # 7. EXTRACT POSITIVE CLASS PROBABILITIES
    # ========================================================

    @staticmethod
    def _positive_probabilities(
        model,
        embeddings
    ):
        """
        Extract the probability of each error category.

        The resulting matrix contains five columns:

            P(L)
            P(M)
            P(O)
            P(P)
            P(S)
        """

        probabilities = model.predict_proba(
            embeddings
        )

        columns = []

        for estimator, class_probabilities in zip(
            model.estimators_,
            probabilities
        ):

            positive_indices = np.flatnonzero(
                estimator.classes_ == 1
            )

            if len(positive_indices) == 0:

                columns.append(
                    np.zeros(
                        len(embeddings),
                        dtype=np.float32
                    )
                )

            else:

                columns.append(
                    class_probabilities[
                        :,
                        positive_indices[0]
                    ]
                )

        return np.column_stack(
            columns
        ).astype(np.float32)


    # ========================================================
    # 8. PROCESS PREDICTED ERROR SPANS
    # ========================================================

    @staticmethod
    def _span_features(predicted_offsets):
        """
        Convert predicted start and stop positions into
        three numerical features.

        The positions are restricted to [0, 1].
        """

        offsets = np.clip(
            predicted_offsets,
            0.0,
            1.0
        )

        start = offsets[:, 0]

        stop = np.maximum(
            offsets[:, 1],
            start
        )

        width = stop - start

        return np.column_stack(
            (
                start,
                stop,
                width
            )
        ).astype(np.float32)


    # ========================================================
    # 9. FIT AUXILIARY MODELS
    # ========================================================

    def _fit_models(
        self,
        embeddings,
        rows
    ):
        """
        Fit the final auxiliary models using all training data.

        These models are subsequently used for development,
        test and real-world prediction.
        """

        error_targets = self._error_type_targets(
            rows
        )

        span_targets, span_valid = (
            self._error_span_targets(rows)
        )

        if len(np.unique(error_targets, axis=0)) < 2:

            raise ValueError(
                "SuperLim error-label annotations "
                "do not contain enough variation."
            )

        if span_valid.sum() < 10:

            raise ValueError(
                "Too few valid error spans to train "
                "the auxiliary span model."
            )

        # ----------------------------------------------------
        # Train error category classifier
        # ----------------------------------------------------

        self.error_type_model = (
            self._build_error_type_model(
                self.random_state
            )
        )

        self.error_type_model.fit(
            embeddings,
            error_targets
        )

        # ----------------------------------------------------
        # Train error span regression model
        # ----------------------------------------------------

        self.error_span_model = Ridge(
            alpha=1.0
        )

        # Only examples with valid error spans are used.
        self.error_span_model.fit(
            embeddings[span_valid],
            span_targets[span_valid]
        )


    # ========================================================
    # 10. OUT-OF-FOLD FEATURE GENERATION
    # ========================================================

    def fit_transform_oof(
        self,
        embeddings,
        rows
    ):
        """
        Generate auxiliary features for training.

        Out-of-fold predictions are essential.

        For each fold:

            1. Train auxiliary models on the other folds.
            2. Predict annotations for the held-out fold.
            3. Store the predictions.

        This prevents the final SVR from receiving predictions
        generated by auxiliary models that have already seen
        the corresponding training annotations.
        """

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        if len(embeddings) != len(rows):

            raise ValueError(
                "Embedding count does not match "
                "the number of SuperLim rows."
            )

        if len(rows) <= self.n_splits:

            raise ValueError(
                "Not enough training examples "
                "for the requested OOF folds."
            )

        error_targets = self._error_type_targets(
            rows
        )

        span_targets, span_valid = (
            self._error_span_targets(rows)
        )

        oof_error_types = np.zeros(
            (
                len(rows),
                ERROR_TYPE_FEATURE_COUNT
            ),
            dtype=np.float32
        )

        oof_span_offsets = np.zeros(
            (
                len(rows),
                2
            ),
            dtype=np.float32
        )

        splitter = KFold(
            n_splits=self.n_splits,
            shuffle=True,
            random_state=self.random_state
        )

        # ----------------------------------------------------
        # Generate out-of-fold predictions
        # ----------------------------------------------------

        for fold_number, (
            fit_indices,
            holdout_indices
        ) in enumerate(
            splitter.split(embeddings),
            start=1
        ):

            print(
                f"Generating auxiliary out-of-fold "
                f"features: fold {fold_number}/{self.n_splits}"
            )

            # -----------------------------------------------
            # Error category predictions
            # -----------------------------------------------

            type_model = (
                self._build_error_type_model(
                    self.random_state
                )
            )

            type_model.fit(
                embeddings[fit_indices],
                error_targets[fit_indices]
            )

            oof_error_types[holdout_indices] = (
                self._positive_probabilities(
                    type_model,
                    embeddings[holdout_indices]
                )
            )

            # -----------------------------------------------
            # Error span predictions
            # -----------------------------------------------

            fold_span_indices = fit_indices[
                span_valid[fit_indices]
            ]

            if len(fold_span_indices) < 5:

                raise ValueError(
                    "A cross-validation fold contains "
                    "too few annotated error spans."
                )

            span_model = Ridge(
                alpha=1.0
            )

            span_model.fit(
                embeddings[fold_span_indices],
                span_targets[fold_span_indices]
            )

            oof_span_offsets[holdout_indices] = (
                span_model.predict(
                    embeddings[holdout_indices]
                )
            )

        # ----------------------------------------------------
        # Fit final auxiliary models on all training data
        # ----------------------------------------------------

        self._fit_models(
            embeddings,
            rows
        )

        # ----------------------------------------------------
        # Combine auxiliary features
        # ----------------------------------------------------

        return np.column_stack(
            (
                oof_error_types,
                self._span_features(
                    oof_span_offsets
                )
            )
        ).astype(np.float32)


    # ========================================================
    # 11. INFERENCE FEATURE GENERATION
    # ========================================================

    def transform(self, embeddings):
        """
        Generate auxiliary features for unseen sentences.

        No metadata or annotations are required.

        The saved auxiliary models predict the error categories
        and error positions directly from sentence embeddings.
        """

        if (
            self.error_type_model is None
            or self.error_span_model is None
        ):

            raise RuntimeError(
                "Auxiliary models have not been fitted."
            )

        embeddings = np.asarray(
            embeddings,
            dtype=np.float32
        )

        # Predict grammatical error categories.
        error_types = self._positive_probabilities(
            self.error_type_model,
            embeddings
        )

        # Predict normalized error positions.
        span_offsets = self.error_span_model.predict(
            embeddings
        )

        span_features = self._span_features(
            span_offsets
        )

        # Return the same eight features as training.
        return np.column_stack(
            (
                error_types,
                span_features
            )
        ).astype(np.float32)
