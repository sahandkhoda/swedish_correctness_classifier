"""Train leakage-aware SuperLim grammaticality models and ablations."""

import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from transformers import set_seed

from config.common_config import BATCH_SIZE, SVR_C, SEED
from config.superlim_config import (
    TRAIN_FILE, DEV_FILE, MODEL, BETA, SCORE_THRESHOLD,
    AUXILIARY_FOLDS, MIN_ERROR_LABEL_COUNT, ERROR_LABEL_RANDOM_STATE,
)
from utils.data_loader.superlim_loader import superlim_loader
from utils.encoder import load_encoder, embed
from utils.calculate_metrics import calculate_metrics
from utils.superlim_features import SuperLimAuxiliaryFeatures, build_corrected_sentences


def validate_splits(train_rows, dev_rows):
    if len(train_rows) < 10 or len(dev_rows) < 2:
        raise ValueError("SuperLim training/development split is unexpectedly small.")
    for name, rows in (("training", train_rows), ("development", dev_rows)):
        if {row["label"] for row in rows} != {"correct", "incorrect"}:
            raise ValueError(f"The {name} split must contain both classes.")


def make_regressor():
    return make_pipeline(StandardScaler(), SVR(C=SVR_C, kernel="rbf"))


def evaluate_regressor(model, X, y):
    predictions = np.clip(model.predict(X), 0.0, 1.0)
    return predictions, calculate_metrics(
        predictions, y, score_threshold=SCORE_THRESHOLD, beta=BETA
    )


def print_metrics(title, metrics):
    print(f"\n{title}")
    print("-" * 55)
    for name, value in metrics.items():
        print(f"{name.upper():<25}: {value:.4f}" if np.isfinite(value)
              else f"{name.upper():<25}: Not available")


def train():
    set_seed(SEED)
    print("Loading official SuperLim splits...")
    train_rows = superlim_loader(TRAIN_FILE)
    dev_rows = superlim_loader(DEV_FILE)
    validate_splits(train_rows, dev_rows)

    print("\nLoading ModernBERT and extracting embeddings...")
    tokenizer, encoder = load_encoder()
    X_train = embed([row["text"] for row in train_rows], tokenizer, encoder, BATCH_SIZE)
    X_dev = embed([row["text"] for row in dev_rows], tokenizer, encoder, BATCH_SIZE)
    y_train = np.asarray([row["score"] for row in train_rows], dtype=np.float32)
    y_dev = np.asarray([row["score"] for row in dev_rows], dtype=np.float32)

    print(f"Training embeddings: {X_train.shape}")
    print(f"Development embeddings: {X_dev.shape}")

    print("\nGenerating out-of-fold auxiliary training features...")
    feature_builder = SuperLimAuxiliaryFeatures(
        n_splits=AUXILIARY_FOLDS,
        min_class_count=MIN_ERROR_LABEL_COUNT,
        random_state=ERROR_LABEL_RANDOM_STATE,
    )
    corrected_texts, correction_indices = build_corrected_sentences(train_rows)
    print("\nEmbedding reconstructed corrected sentences...")
    correction_embeddings = embed(corrected_texts, tokenizer, encoder, BATCH_SIZE)

    (
        train_error_probs,
        train_span_positions,
        train_correction_features,
    ) = feature_builder.fit_transform_oof(
        X_train, train_rows, correction_embeddings, correction_indices
    )
    (
        dev_error_probs,
        dev_span_positions,
        dev_correction_features,
    ) = feature_builder.transform(X_dev)

    # Feature ablations. All auxiliary features are predictions from sentence
    # embeddings; gold annotations are used only as OOF training targets.
    train_features = {
        "baseline": X_train,
        "error_label": np.hstack([X_train, train_error_probs]),
        "error_span": np.hstack([X_train, train_span_positions]),
        "correction": np.hstack([X_train, train_correction_features]),
        "all": np.hstack([X_train, train_error_probs, train_span_positions, train_correction_features]),
    }
    dev_features = {
        "baseline": X_dev,
        "error_label": np.hstack([X_dev, dev_error_probs]),
        "error_span": np.hstack([X_dev, dev_span_positions]),
        "correction": np.hstack([X_dev, dev_correction_features]),
        "all": np.hstack([X_dev, dev_error_probs, dev_span_positions, dev_correction_features]),
    }

    models, validation = {}, {}
    for feature_set in ("baseline", "error_label", "error_span", "correction", "all"):
        print(f"\nTraining SVR: {feature_set}")
        model = make_regressor()
        model.fit(train_features[feature_set], y_train)
        predictions, metrics = evaluate_regressor(model, dev_features[feature_set], y_dev)
        models[feature_set] = model
        validation[feature_set] = metrics
        print_metrics(f"Development results: {feature_set}", metrics)

    # Save the auxiliary models and all ablation regressors in one artifact.
    artifact = {
        "artifact_version": 2,
        "feature_builder": feature_builder,
        "models": models,
        "selected_model": "all",
        "embedding_dim": int(X_train.shape[1]),
        "feature_sets": list(models.keys()),
        "validation_metrics": validation,
        "score_threshold": SCORE_THRESHOLD,
    }
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL)

    print("\n" + "=" * 60)
    print("SUPERLIM FEATURE ABLATION SUMMARY (DEVELOPMENT SET)")
    print("=" * 60)
    metric_names = list(next(iter(validation.values())).keys())
    print(f"{'Feature set':<18}" + "".join(f"{name:>19}" for name in metric_names))
    for feature_set, metrics in validation.items():
        print(f"{feature_set:<18}" + "".join(
            f"{metrics[name]:>19.4f}" if np.isfinite(metrics[name]) else f"{'NaN':>19}"
            for name in metric_names
        ))

    print(f"\nSaved model bundle: {MODEL}")
    print("Inference: sentence -> ModernBERT -> auxiliary predictions -> selected SVR")
    print("Note: development results are validation results, not final test results.")
    return validation


if __name__ == "__main__":
    train()
