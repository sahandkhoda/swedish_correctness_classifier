"""Leakage-aware auxiliary feature learning for SuperLim.

Gold annotations are training targets, never direct classifier inputs.
Training-row auxiliary features are generated out-of-fold so an auxiliary
model never predicts a row's annotations from a model trained on that row.
At inference, all auxiliary models receive only sentence embeddings.
"""

from collections import Counter

import numpy as np
from sklearn.linear_model import Ridge, SGDClassifier
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.random_projection import GaussianRandomProjection


class SuperLimAuxiliaryFeatures:
    """Create OOF error-label, error-span, and corrected-sentence features."""

    def __init__(self, n_splits=5, min_class_count=25, random_state=42,
                 correction_components=64):
        self.n_splits = int(n_splits)
        self.min_class_count = int(min_class_count)
        self.random_state = int(random_state)
        self.correction_components = int(correction_components)
        self.error_classifier = None
        self.span_regressor = None
        self.correction_regressor = None
        self.correction_projector = None
        self.error_classes_ = None
        self.embedding_dim_ = None

    @staticmethod
    def _error_class(row):
        if row["label"] == "correct":
            return "__NO_ERROR__"
        raw = row.get("error_label")
        if not isinstance(raw, str) or not raw.strip():
            return "__UNKNOWN_ERROR__"
        parts = sorted({part.strip() for part in raw.split(",") if part.strip()})
        return "|".join(parts) if parts else "__UNKNOWN_ERROR__"

    def _prepare_error_targets(self, rows):
        raw_targets = [self._error_class(row) for row in rows]
        counts = Counter(raw_targets)
        targets = [
            value if counts[value] >= self.min_class_count else "__OTHER_ERROR__"
            for value in raw_targets
        ]
        classes = sorted(set(targets))
        if len(classes) < 2:
            raise ValueError("Auxiliary error classification requires at least two target classes.")
        class_counts = Counter(targets)
        too_small = {name: count for name, count in class_counts.items() if count < self.n_splits}
        if too_small:
            raise ValueError(
                "Some auxiliary error classes have fewer examples than the number of folds. "
                f"Increase MIN_ERROR_LABEL_COUNT or reduce AUXILIARY_FOLDS: {too_small}"
            )
        return np.asarray(targets, dtype=object), classes

    @staticmethod
    def _make_classifier(seed):
        return make_pipeline(
            StandardScaler(),
            SGDClassifier(
                loss="log_loss", alpha=1e-4, max_iter=1500, tol=1e-3,
                class_weight="balanced", random_state=seed,
            ),
        )

    @staticmethod
    def _make_regressor(alpha=100.0):
        return make_pipeline(StandardScaler(), Ridge(alpha=alpha))

    @staticmethod
    def _span_targets(rows, indices):
        values, valid_indices = [], []
        for index in indices:
            row = rows[index]
            start, stop = row.get("error_span_start"), row.get("error_span_stop")
            length = max(len(row["text"]), 1)
            # Gold span annotations are expected only for incorrect rows.
            if row.get("label") != "incorrect" or start is None or stop is None:
                continue
            values.append([start / length, stop / length])
            valid_indices.append(index)
        if not values:
            return np.empty((0, 2), dtype=float), np.asarray([], dtype=int)
        return np.asarray(values, dtype=float), np.asarray(valid_indices, dtype=int)

    def fit_transform_oof(self, embeddings, rows, correction_embeddings, correction_indices):
        """Fit final auxiliary models and return OOF auxiliary train features.

        correction_embeddings contains ModernBERT embeddings of reconstructed
        corrected sentences, aligned with correction_indices (row indices in
        `rows`). The correction target is compressed with a fixed random
        projection, not a data-fitted dimensionality reduction.
        """
        X = np.asarray(embeddings, dtype=np.float32)
        correction_embeddings = np.asarray(correction_embeddings, dtype=np.float32)
        correction_indices = np.asarray(correction_indices, dtype=int)
        if X.ndim != 2 or len(X) != len(rows):
            raise ValueError("Embeddings must be a 2D array aligned with dataset rows.")
        if len(rows) < self.n_splits:
            raise ValueError("Not enough training examples for the requested OOF folds.")
        if correction_embeddings.ndim != 2 or len(correction_embeddings) != len(correction_indices):
            raise ValueError("Correction embeddings and correction indices must align.")
        if correction_embeddings.shape[1] != X.shape[1]:
            raise ValueError("Sentence and corrected-sentence embedding dimensions differ.")
        if len(correction_indices) < self.n_splits or len(set(correction_indices.tolist())) != len(correction_indices):
            raise ValueError("Insufficient or duplicate corrected-sentence indices.")
        if np.any(correction_indices < 0) or np.any(correction_indices >= len(rows)):
            raise ValueError("Correction indices are outside the training row range.")

        self.embedding_dim_ = X.shape[1]
        targets, classes = self._prepare_error_targets(rows)
        self.error_classes_ = classes
        class_to_column = {name: i for i, name in enumerate(classes)}
        oof_probabilities = np.zeros((len(rows), len(classes)), dtype=np.float32)
        splitter = StratifiedKFold(
            n_splits=self.n_splits, shuffle=True, random_state=self.random_state
        )

        for fold, (fit_idx, hold_idx) in enumerate(splitter.split(X, targets), start=1):
            classifier = self._make_classifier(self.random_state + fold)
            classifier.fit(X[fit_idx], targets[fit_idx])
            fold_probabilities = classifier.predict_proba(X[hold_idx])
            fold_classes = classifier[-1].classes_
            for source_column, class_name in enumerate(fold_classes):
                oof_probabilities[hold_idx, class_to_column[class_name]] = fold_probabilities[:, source_column]
            print(f"Auxiliary error classifier: completed OOF fold {fold}/{self.n_splits}")

        self.error_classifier = self._make_classifier(self.random_state)
        self.error_classifier.fit(X, targets)

        # Predict error-span position from text embeddings. No span-presence
        # feature is created because annotation presence reveals the label.
        oof_spans = np.zeros((len(rows), 2), dtype=np.float32)
        all_indices = np.arange(len(rows))
        span_splitter = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for fold, (fit_idx, hold_idx) in enumerate(span_splitter.split(all_indices), start=1):
            span_targets, span_indices = self._span_targets(rows, fit_idx)
            if len(span_indices) < 2:
                raise ValueError("Insufficient annotated spans to train auxiliary span regressors.")
            span_model = self._make_regressor()
            span_model.fit(X[span_indices], span_targets)
            oof_spans[hold_idx] = span_model.predict(X[hold_idx])
            print(f"Auxiliary span regressor: completed OOF fold {fold}/{self.n_splits}")
        final_span_targets, final_span_indices = self._span_targets(rows, all_indices)
        if len(final_span_indices) < 2:
            raise ValueError("Insufficient annotated spans to fit the final span regressor.")
        self.span_regressor = self._make_regressor()
        self.span_regressor.fit(X[final_span_indices], final_span_targets)

        # Compress corrected-sentence embeddings with a fixed random map.
        # Unlike PCA, this projection does not estimate components from held-out
        # target embeddings, so it does not introduce fold-level target leakage.
        n_components = min(self.correction_components, correction_embeddings.shape[1])
        self.correction_projector = GaussianRandomProjection(
            n_components=n_components, random_state=self.random_state
        )
        projected_corrections = self.correction_projector.fit_transform(correction_embeddings)
        projected_corrections = np.asarray(projected_corrections, dtype=np.float32)

        row_to_correction = {int(row_index): pos for pos, row_index in enumerate(correction_indices)}
        oof_corrections = np.zeros((len(rows), n_components), dtype=np.float32)
        correction_splitter = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for fold, (fit_idx, hold_idx) in enumerate(correction_splitter.split(all_indices), start=1):
            fold_correction_rows = [int(i) for i in fit_idx if int(i) in row_to_correction]
            target_positions = [row_to_correction[i] for i in fold_correction_rows]
            if len(target_positions) < 2:
                raise ValueError("Insufficient corrected sentences in an OOF fold.")
            correction_model = self._make_regressor()
            correction_model.fit(X[fold_correction_rows], projected_corrections[target_positions])
            oof_corrections[hold_idx] = correction_model.predict(X[hold_idx])
            print(f"Auxiliary correction regressor: completed OOF fold {fold}/{self.n_splits}")

        self.correction_regressor = self._make_regressor()
        self.correction_regressor.fit(X[correction_indices], projected_corrections)

        return (
            oof_probabilities,
            np.clip(oof_spans, 0.0, 1.0),
            oof_corrections,
        )

    def transform(self, embeddings):
        """Generate auxiliary features for dev/test/unseen sentences."""
        X = np.asarray(embeddings, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != self.embedding_dim_:
            raise ValueError(f"Expected embeddings with shape (n, {self.embedding_dim_}); got {X.shape}.")
        if any(model is None for model in (self.error_classifier, self.span_regressor, self.correction_regressor)):
            raise RuntimeError("Auxiliary feature models have not been fitted.")

        probabilities = self.error_classifier.predict_proba(X)
        fitted_classes = self.error_classifier[-1].classes_
        ordered_probabilities = np.zeros((len(X), len(self.error_classes_)), dtype=np.float32)
        class_to_column = {name: i for i, name in enumerate(self.error_classes_)}
        for source_column, class_name in enumerate(fitted_classes):
            ordered_probabilities[:, class_to_column[class_name]] = probabilities[:, source_column]

        span_positions = np.clip(self.span_regressor.predict(X), 0.0, 1.0).astype(np.float32)
        correction_features = np.asarray(self.correction_regressor.predict(X), dtype=np.float32)
        return ordered_probabilities, span_positions, correction_features


def build_corrected_sentences(rows):
    """Reconstruct corrected training sentences from gold span/pair metadata.

    Returns `(corrected_texts, row_indices)`. Rows are included only when the
    annotated incorrect span exactly matches the corresponding sentence slice.
    """
    corrected_texts, row_indices = [], []
    skipped = 0
    for index, row in enumerate(rows):
        if row.get("label") != "incorrect":
            continue
        start, stop = row.get("error_span_start"), row.get("error_span_stop")
        incorrect_span = row.get("confusion_incorrect_span")
        correction = row.get("confusion_correction")
        if (
            start is None or stop is None
            or not isinstance(incorrect_span, str)
            or not isinstance(correction, str)
            or row["text"][start:stop] != incorrect_span
        ):
            skipped += 1
            continue
        corrected = row["text"][:start] + correction + row["text"][stop:]
        if not corrected.strip():
            skipped += 1
            continue
        corrected_texts.append(corrected)
        row_indices.append(index)
    if not corrected_texts:
        raise ValueError("No valid corrected sentences could be reconstructed from SuperLim metadata.")
    print(f"Reconstructed corrected sentences: {len(corrected_texts)} (skipped: {skipped})")
    return corrected_texts, np.asarray(row_indices, dtype=int)
