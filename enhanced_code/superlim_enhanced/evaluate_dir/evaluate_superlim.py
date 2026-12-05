"""Evaluate all SuperLim model variants on the official test split."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from config.common_config import BATCH_SIZE
from config.superlim_config import TEST_FILE, MODEL, OUTPUT_SCORES, BETA, SCORE_THRESHOLD
from utils.data_loader.superlim_loader import superlim_loader
from utils.calculate_metrics import calculate_metrics
from predict_dir.predict_superlim import predict_feature_sets


def evaluate(input_path=TEST_FILE, model_path=MODEL, output_path=OUTPUT_SCORES,
             batch_size=BATCH_SIZE, feature_set="all"):
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    print("\nLoading official SuperLim test dataset...")
    rows = superlim_loader(input_path)
    texts = [row["text"] for row in rows]
    y_true = np.asarray([row["score"] for row in rows], dtype=float)

    print("\nGenerating predictions for available feature sets...")
    start = time.perf_counter()
    prediction_sets = predict_feature_sets(texts, model_path, batch_size)
    elapsed = time.perf_counter() - start

    metrics_by_set = {}
    for name, predictions in prediction_sets.items():
        if len(predictions) != len(rows) or not np.all(np.isfinite(predictions)):
            raise ValueError(f"Invalid predictions produced for feature set {name!r}.")
        metrics_by_set[name] = calculate_metrics(
            predictions, y_true, score_threshold=SCORE_THRESHOLD, beta=BETA
        )

    if feature_set not in prediction_sets:
        raise ValueError(f"Requested feature set {feature_set!r} is not available in the loaded model.")
    selected_predictions = prediction_sets[feature_set]
    predicted_labels = np.where(selected_predictions >= SCORE_THRESHOLD, "correct", "incorrect")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        for index, (score, label) in enumerate(zip(selected_predictions, predicted_labels)):
            file.write(json.dumps({
                "id": str(index),
                "score": float(score),
                "predicted_label": str(label),
            }, ensure_ascii=False) + "\n")

    samples_per_minute = len(rows) / elapsed * 60 if elapsed > 0 else float("inf")
    print("\n" + "=" * 72)
    print("SUPERLIM TEST EVALUATION — FEATURE ABLATIONS")
    print("=" * 72)
    print(f"Test examples: {len(rows)} | Threshold: {SCORE_THRESHOLD} | F-beta: {BETA}")
    for name, metrics in metrics_by_set.items():
        print(f"\n{name.upper()}")
        print("-" * 50)
        for metric, value in metrics.items():
            print(f"{metric.upper():<25}: {value:.4f}" if np.isfinite(value)
                  else f"{metric.upper():<25}: Not available")

    print("\nSelected feature set distribution:")
    print(f"Predicted correct  : {int(np.sum(predicted_labels == 'correct'))}")
    print(f"Predicted incorrect: {int(np.sum(predicted_labels == 'incorrect'))}")
    print(f"Total inference time: {elapsed:.2f} seconds")
    print(f"Samples/minute: {samples_per_minute:.2f}")
    print(f"Predictions saved to: {output_path}")
    print("=" * 72)
    return metrics_by_set


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the SuperLim grammaticality model.")
    parser.add_argument("--input", default=str(TEST_FILE))
    parser.add_argument("--model", default=str(MODEL))
    parser.add_argument("--output", default=str(OUTPUT_SCORES))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--feature-set", choices=("baseline", "error_label", "error_span", "correction", "all"), default="all")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    evaluate(args.input, args.model, args.output, args.batch_size, args.feature_set)
