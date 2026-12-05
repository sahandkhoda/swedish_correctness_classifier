"""SuperLim prediction using the saved leakage-aware model bundle."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from config.common_config import BATCH_SIZE, MIN_SCORE, MAX_SCORE
from config.superlim_config import MODEL, OUTPUT_SCORES, SCORE_THRESHOLD
from utils.directories import ROOT_DIR
from utils.encoder import load_encoder, embed

FEATURE_SETS = ("baseline", "error_label", "error_span", "correction", "all")


def resolve_model_path(model_path):
    path = Path(model_path)
    if not path.is_absolute():
        path = ROOT_DIR / path
    if not path.is_file():
        raise FileNotFoundError(f"Trained SuperLim model not found: {path}. Run train_superlim.py first.")
    return path


def load_model_artifact(model_path=MODEL):
    path = resolve_model_path(model_path)
    return joblib.load(path)


def predict_from_embeddings(embeddings, artifact, feature_set="all"):
    """Predict from precomputed embeddings; useful for efficient ablation evaluation."""
    X = np.asarray(embeddings, dtype=np.float32)
    if isinstance(artifact, dict) and artifact.get("artifact_version") == 2:
        if feature_set not in FEATURE_SETS:
            raise ValueError(f"Unknown feature_set {feature_set!r}; choose from {FEATURE_SETS}.")
        if feature_set == "baseline":
            features = X
        else:
            error_probs, span_positions, correction_features = artifact["feature_builder"].transform(X)
            if feature_set == "error_label":
                features = np.hstack([X, error_probs])
            elif feature_set == "error_span":
                features = np.hstack([X, span_positions])
            elif feature_set == "correction":
                features = np.hstack([X, correction_features])
            else:
                features = np.hstack([X, error_probs, span_positions, correction_features])
        model = artifact["models"][feature_set]
    else:
        # Backward compatibility with the original joblib StandardScaler + SVR.
        if feature_set != "baseline":
            raise ValueError("This is a legacy sentence-only model; use feature_set='baseline'.")
        features, model = X, artifact
    scores = model.predict(features)
    return np.clip(scores, MIN_SCORE, MAX_SCORE)


def predict_feature_sets(texts, model_path=MODEL, batch_size=BATCH_SIZE):
    """Embed texts once and return predictions for all saved ablation models."""
    if not texts:
        raise ValueError("No sentences were provided for prediction.")
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    artifact = load_model_artifact(model_path)
    print("\nLoading ModernBERT...")
    tokenizer, encoder = load_encoder()
    print("\nExtracting sentence embeddings...")
    embeddings = embed(texts, tokenizer, encoder, batch_size)

    if not (isinstance(artifact, dict) and artifact.get("artifact_version") == 2):
        return {"baseline": predict_from_embeddings(embeddings, artifact, "baseline")}

    error_probs, span_positions, correction_features = artifact["feature_builder"].transform(embeddings)
    feature_matrices = {
        "baseline": embeddings,
        "error_label": np.hstack([embeddings, error_probs]),
        "error_span": np.hstack([embeddings, span_positions]),
        "correction": np.hstack([embeddings, correction_features]),
        "all": np.hstack([embeddings, error_probs, span_positions, correction_features]),
    }
    return {
        name: np.clip(artifact["models"][name].predict(matrix), MIN_SCORE, MAX_SCORE)
        for name, matrix in feature_matrices.items()
    }


def predict_texts(texts, model_path=MODEL, batch_size=BATCH_SIZE, feature_set="all"):
    """Shared inference function used by the checker and prediction script."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature_set {feature_set!r}; choose from {FEATURE_SETS}.")
    if not texts:
        raise ValueError("No sentences were provided for prediction.")
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    artifact = load_model_artifact(model_path)
    print("\nLoading ModernBERT...")
    tokenizer, encoder = load_encoder()
    print("\nExtracting sentence embeddings...")
    embeddings = embed(texts, tokenizer, encoder, batch_size)
    return predict_from_embeddings(embeddings, artifact, feature_set)


def load_input(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    rows, identifiers = [], set()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at line {line_number}.") from exc
            if not isinstance(row, dict) or "id" not in row:
                raise ValueError(f"Each input row must be an object containing 'id' (line {line_number}).")
            if not isinstance(row.get("text"), str) or not row["text"].strip():
                raise ValueError(f"Missing or invalid 'text' at line {line_number}.")
            identifier = str(row["id"])
            if identifier in identifiers:
                raise ValueError(f"Duplicate ID at line {line_number}: {identifier}")
            identifiers.add(identifier)
            rows.append({"id": identifier, "text": row["text"].strip()})
    if not rows:
        raise ValueError("The input file contains no valid sentences.")
    return rows


def predict(input_path, output_path=OUTPUT_SCORES, model_path=MODEL,
            batch_size=BATCH_SIZE, feature_set="all"):
    rows = load_input(input_path)
    texts = [row["text"] for row in rows]
    predictions = predict_texts(texts, model_path, batch_size, feature_set)
    labels = np.where(predictions >= SCORE_THRESHOLD, "correct", "incorrect")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for row, score, label in zip(rows, predictions, labels):
            file.write(json.dumps({
                "id": row["id"],
                "score": float(score),
                "predicted_label": str(label),
            }, ensure_ascii=False) + "\n")

    print(f"\nPredictions saved to: {output_path}")
    print(f"Feature set: {feature_set}")
    print(f"Predicted correct: {int(np.sum(labels == 'correct'))}")
    print(f"Predicted incorrect: {int(np.sum(labels == 'incorrect'))}")
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Swedish grammaticality using SuperLim.")
    parser.add_argument("--input", required=True, help="JSONL input containing id and text.")
    parser.add_argument("--output", default=str(OUTPUT_SCORES))
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--feature-set", choices=FEATURE_SETS, default="all")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    predict(args.input, args.output, args.model, args.batch_size, args.feature_set)
