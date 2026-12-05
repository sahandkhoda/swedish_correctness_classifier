# SuperLim feature-enhanced pipeline

This bundle contains replacement SuperLim files and one new helper module. Copy the files into the matching locations in the existing project, preserving the existing `config`, `utils`, `train_dir`, `predict_dir`, and `evaluate_dir` layout.

## Files

- `config/superlim_config.py` — SuperLim-specific paths and auxiliary feature settings.
- `utils/data_loader/superlim_loader.py` — validates the JSONL records and retains the original metadata.
- `utils/superlim_features.py` — new leakage-aware auxiliary feature builder.
- `train_dir/train_superlim.py` — trains a baseline and four feature ablations; saves them in one model bundle.
- `predict_dir/predict_superlim.py` — sentence-only prediction using the saved bundle.
- `evaluate_dir/evaluate_superlim.py` — evaluates all available variants on the official test split.

No changes are required to ScaLA, `utils/encoder.py`, `utils/calculate_metrics.py`, `config/common_config.py`, or `grammaticality_checker.py`.

## Feature design

The model uses only sentence embeddings at inference. The `error_label` and `error_span` annotations are auxiliary training targets. Training-row auxiliary features are generated out-of-fold; the final auxiliary models are fitted on all training rows and used to generate development/test/inference features.

- `baseline`: ModernBERT sentence embeddings.
- `error_label`: embeddings plus out-of-fold/predicted error-category probabilities.
- `error_span`: embeddings plus predicted normalized start/stop positions.
- `correction`: embeddings plus a predicted low-dimensional representation of the corrected sentence.
- `all`: embeddings plus all three auxiliary feature groups.

The `error_span` missingness flag is deliberately not used because its presence reveals the grammaticality label. Instead, the `error_span` and `confusion_pair` annotations are used to reconstruct corrected training sentences. Their ModernBERT embeddings are compressed using a fixed random projection, and a ridge regressor learns to predict that representation from the original sentence embedding. The correction text itself is never provided at inference. `education_level`, `l1`, and `data_source` are not used because the standard prediction interface accepts only sentence text; `data_source` is also a dataset-construction shortcut.

## Install/copy and run

1. Copy the six modified files into the corresponding locations (the unchanged `scala_loader.py` is included only to make the package contents easier to inspect; retain your existing copy) in the existing project.
2. Install the same project dependencies already required by the original pipeline (`torch`, `transformers`, `scikit-learn`, `numpy`, `joblib`, `scipy`).
3. From the project root, run:

   `python train_dir/train_superlim.py`

4. Evaluate the official test set and compare feature ablations:

   `python evaluate_dir/evaluate_superlim.py`

5. Predict new sentences using the existing JSONL interface:

   `python predict_dir/predict_superlim.py --input path/to/input.jsonl --output path/to/output.jsonl`

Choose a model variant with `--feature-set baseline|error_label|error_span|correction|all`.

The model artifact is written to the configured `MODEL` path. Training results are not pre-populated; run the experiments to obtain actual measurements.

## Methodological caveat

The official dataset documentation describes paired corrected/incorrect sentences but the JSONL rows do not expose a pair/group identifier. OOF stacking prevents direct in-fold annotation memorization, but it cannot guarantee that related sentence pairs are kept in the same OOF fold. Treat ablation results as empirical and inspect potential pair overlap if a reliable grouping key becomes available.
