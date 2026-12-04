
"""
Swedish Grammaticality Prediction - SuperLim

Pipeline:
    1. Read sentences from JSONL.
    2. Load pretrained ModernBERT.
    3. Extract sentence embeddings.
    4. Load the trained SuperLim SVR pipeline.
    5. Predict grammaticality scores.
    6. Clip scores to [0, 1].
    7. Save predictions as JSONL.

Input:
    {"id": 1, "text": "Swedish sentence."}

Output:
    {"id": 1, "score": 0.85}

Score interpretation:
    0.0 = Incorrect
    1.0 = Correct
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path    # file and directory path handling
import numpy as np          # numerical operations and array handling
import json                 # for json files handling
import joblib               # save and load trained models

import argparse
import torch

from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModel,
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

MODEL_NAME = "AI-Sweden-Models/ModernBERT-large"

ROOT_DIR = Path(__file__).resolve().parent

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DEFAULT_MODEL = ROOT_DIR / "svr.joblib_superlim"

MAX_LENGTH = 128

DEFAULT_BATCH_SIZE = 16


# ============================================================
# 3. LOAD MODERNBERT
# ============================================================

def load_encoder():
    """
    Load the pretrained ModernBERT tokenizer and encoder.

    ModernBERT is used as a frozen feature extractor.
    """

    print(f"Loading encoder: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    )

    model = model.to(DEVICE)

    model.eval()

    return tokenizer, model


# ============================================================
# 4. EXTRACT SENTENCE EMBEDDINGS
# ============================================================

@torch.inference_mode()
def embed(
    texts,
    tokenizer,
    encoder,
    batch_size=DEFAULT_BATCH_SIZE
):
    """
    Convert sentences into fixed-size ModernBERT embeddings.

    Mean pooling is applied over real tokens only.
    Padding tokens are excluded using the attention mask.

    This implementation must remain consistent with training.
    """

    if not texts:
        return np.empty(
            (0, encoder.config.hidden_size),
            dtype=np.float32
        )

    if batch_size < 1:
        raise ValueError(
            "Batch size must be at least 1."
        )

    # Tokenize each batch and pad sentences to equal length.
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

        # Move inputs to GPU or CPU.
        input_ids = batch["input_ids"].to(DEVICE)

        attention_mask = batch["attention_mask"].to(DEVICE)

        # Obtain contextual token representations.
        outputs = encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden_states = outputs.last_hidden_state.float()

        # Exclude padding tokens from mean pooling.
        mask = attention_mask.unsqueeze(-1).float()

        summed_embeddings = (
            hidden_states * mask
        ).sum(dim=1)

        token_counts = mask.sum(
            dim=1
        ).clamp(min=1)

        sentence_embeddings = (
            summed_embeddings / token_counts
        )

        embeddings.append(
            sentence_embeddings.cpu().numpy()
        )

    return np.concatenate(
        embeddings,
        axis=0
    )


# ============================================================
# 5. LOAD INPUT DATA
# ============================================================

def load_input(path):
    """
    Load and validate prediction input JSONL.

    Required fields:
        id
        text

    The original SuperLim metadata is not required.
    """

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    rows = []

    seen_ids = set()

    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}."
                ) from error

            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object at line {line_number}."
                )

            if "id" not in row or "text" not in row:
                raise ValueError(
                    f"Missing id or text at line {line_number}."
                )

            identifier = row["id"]

            if identifier in seen_ids:
                raise ValueError(
                    f"Duplicate ID at line {line_number}: "
                    f"{identifier}"
                )

            sentence = row["text"]

            if (
                not isinstance(sentence, str)
                or not sentence.strip()
            ):
                raise ValueError(
                    f"Invalid sentence at line {line_number}."
                )

            seen_ids.add(identifier)

            rows.append({
                "id": identifier,
                "text": sentence.strip()
            })

    if not rows:
        raise ValueError(
            "The input file contains no valid examples."
        )

    return rows


# ============================================================
# 6. GENERATE PREDICTIONS
# ============================================================

def predict(
    input_path,
    output_path,
    model_path,
    batch_size
):
    """
    Generate grammaticality predictions.

    The saved model contains:
        StandardScaler -> SVR

    Therefore, embeddings are passed directly into
    the loaded regression pipeline.
    """

    # --------------------------------------------------------
    # Load input
    # --------------------------------------------------------

    print("\nLoading input data...")

    rows = load_input(input_path)

    texts = [
        row["text"]
        for row in rows
    ]

    print(f"Loaded sentences: {len(texts)}")

    print(f"Using device: {DEVICE}")

    # --------------------------------------------------------
    # Load ModernBERT
    # --------------------------------------------------------

    print("\nLoading ModernBERT...")

    tokenizer, encoder = load_encoder()

    # --------------------------------------------------------
    # Extract embeddings
    # --------------------------------------------------------

    print("\nExtracting embeddings...")

    embeddings = embed(
        texts,
        tokenizer,
        encoder,
        batch_size=batch_size
    )

    print(f"Embedding shape: {embeddings.shape}")

    # --------------------------------------------------------
    # Load trained SVR pipeline
    # --------------------------------------------------------

    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run train_superlim.py first."
        )

    print(f"\nLoading trained model: {model_path}")

    regressor = joblib.load(model_path)

    # --------------------------------------------------------
    # Generate scores
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    scores = regressor.predict(
        embeddings
    )

    # SVR can produce values outside [0, 1].
    scores = np.clip(
        scores,
        0.0,
        1.0
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        for row, score in zip(rows, scores):

            result = {
                "id": row["id"],
                "score": float(score)
            }

            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nPrediction completed.")

    print(f"Predictions saved to: {output_path}")

    print(f"Processed sentences: {len(scores)}")


# ============================================================
# 7. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Predict Swedish grammaticality using SuperLim."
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
        default=str(DEFAULT_MODEL),
        help="Path to the trained SuperLim SVR pipeline."
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of sentences processed per batch."
    )

    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error(
            "--batch-size must be at least 1."
        )

    predict(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        batch_size=args.batch_size
    )
