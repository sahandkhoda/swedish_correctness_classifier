
"""
Predict Swedish grammaticality scores.

The prediction pipeline consists of:

1. ModernBERT: Extracts contextual sentence embeddings.
2. SVR: Predicts grammaticality scores from the embeddings.

Input:
    JSONL containing one example per line:
    {"id": 1, "text": "Swedish sentence"}

Output:
    JSONL containing one prediction per example:
    {"id": 1, "score": 0.85}
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch

from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModel


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Pretrained Swedish ModernBERT model.
MODEL_NAME = "AI-Sweden-Models/ModernBERT-large"

# Resolve the directory containing this script.
ROOT_DIR = Path(__file__).resolve().parent

# Select GPU when available.
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Maximum number of tokens per sentence.
MAX_LENGTH = 128

# Number of sentences processed simultaneously.
BATCH_SIZE = 16


# ============================================================
# 3. LOAD MODERNBERT
# ============================================================

def load_encoder():
    """Load the pretrained ModernBERT tokenizer and encoder."""

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(MODEL_NAME)
    model = model.to(DEVICE)
    model.eval()

    return tokenizer, model


# ============================================================
# 4. EXTRACT SENTENCE EMBEDDINGS
# ============================================================

@torch.inference_mode()
def embed(texts, tokenizer, encoder, batch_size=BATCH_SIZE):
    """
    Convert sentences into fixed-size numerical embeddings.

    Mean pooling is applied over real tokens only.
    Padding tokens are excluded using the attention mask.
    """

    if not texts:
        return np.empty(
            (0, encoder.config.hidden_size),
            dtype=np.float32
        )

    def collate(batch):
        return tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

    embeddings = []

    loader = DataLoader(
        texts,
        batch_size=batch_size,
        collate_fn=collate
    )

    for batch in loader:

        # Move tokenized inputs to the selected device.
        input_ids = batch["input_ids"].to(DEVICE)
        attention_mask = batch["attention_mask"].to(DEVICE)

        # Extract contextual token representations.
        outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden_states = outputs.last_hidden_state.float()

        # Expand attention mask to match embedding dimensions.
        mask = attention_mask.unsqueeze(-1).float()

        # Calculate mean embeddings without including padding.
        summed_embeddings = (hidden_states * mask).sum(dim=1)

        token_counts = mask.sum(dim=1).clamp(min=1)

        sentence_embeddings = summed_embeddings / token_counts

        embeddings.append(sentence_embeddings.cpu().numpy())

    return np.concatenate(embeddings, axis=0)


# ============================================================
# 5. LOAD INPUT DATA
# ============================================================

def load_input(path):
    """Load and validate the input JSONL file."""

    rows = []
    seen_ids = set()

    with open(path, encoding="utf-8") as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number}."
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object on line {line_number}."
                )

            if "id" not in row or "text" not in row:
                raise ValueError(
                    f"Missing 'id' or 'text' on line {line_number}."
                )

            if row["id"] in seen_ids:
                raise ValueError(
                    f"Duplicate ID on line {line_number}: {row['id']}"
                )

            if not isinstance(row["text"], str) or not row["text"].strip():
                raise ValueError(
                    f"Invalid text on line {line_number}."
                )

            seen_ids.add(row["id"])
            rows.append(row)

    return rows


# ============================================================
# 6. GENERATE PREDICTIONS
# ============================================================

def predict(input_file, output_file, model_file):
    """Generate grammaticality scores for the input sentences."""

    # Load the input sentences.
    rows = load_input(input_file)

    if not rows:
        raise ValueError("The input file contains no examples.")

    print(f"Loaded {len(rows)} sentences.")

    print(f"Using device: {DEVICE}")

    # Load ModernBERT and the trained regression model.
    print("\nLoading ModernBERT...")

    tokenizer, encoder = load_encoder()

    print("Loading trained SVR model...")

    regressor = joblib.load(model_file)

    # Extract sentence embeddings.
    print("\nExtracting embeddings...")

    texts = [row["text"] for row in rows]

    embeddings = embed(
        texts,
        tokenizer,
        encoder
    )

    # Predict grammaticality scores.
    print("Generating predictions...")

    scores = regressor.predict(embeddings)

    # SVR predictions are not automatically restricted to [0, 1].
    scores = np.clip(scores, 0.0, 1.0)

    # Write one prediction for every input ID.
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, "w", encoding="utf-8") as file:

        for row, score in zip(rows, scores):

            result = {
                "id": row["id"],
                "score": float(score)
            }

            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    print(f"\nPredictions saved to: {output_file}")
    print(f"Processed {len(rows)} sentences.")


# ============================================================
# 7. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Predict Swedish grammaticality scores."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL containing id and text."
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL containing id and score."
    )

    parser.add_argument(
        "--model",
        default=str(ROOT_DIR / "svr.joblib_superlim"),
        help="Path to the trained SVR model."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Number of sentences processed per batch."
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")

    predict(
        input_file=Path(args.input),
        output_file=Path(args.output),
        model_file=Path(args.model)
    )
