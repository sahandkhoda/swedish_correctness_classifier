"""
Swedish Grammaticality Prediction - ScaLA

Loads a trained SVR model and predicts grammaticality scores
for Swedish sentences.

Pipeline:
    1. Read sentences from a JSONL file.
    2. Load the pretrained ModernBERT encoder.
    3. Extract sentence embeddings.
    4. Load the trained ScaLA SVR pipeline.
    5. Predict grammaticality scores.
    6. Clip scores to the range [0, 1].
    7. Save predictions as JSONL.

Score interpretation:
    0.0 = Incorrect
    1.0 = Correct

The corruption_type field is not required during prediction.
It is metadata from the training dataset, not a model feature.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path    # file and directory path handling
import numpy as np          # numerical operations and array handling
import json
import argparse
import torch
import joblib

from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer, 
    AutoModel
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

# Same pretrained encoder used during ScaLA training.
MODEL_NAME = "AI-Sweden-Models/ModernBERT-large"

# Use GPU when available; otherwise use CPU.
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Default model produced by train_scala.py.
DEFAULT_MODEL = "svr.joblib_scala"

# Keep these settings consistent with training.
MAX_LENGTH = 128
DEFAULT_BATCH_SIZE = 16


# ============================================================
# 3. LOAD MODERNBERT
# ============================================================

def load_encoder():
    """
    Load the pretrained ModernBERT tokenizer and encoder.

    The encoder is used as a frozen feature extractor.
    Its weights are not updated during prediction.

    Returns:
        tokenizer: ModernBERT tokenizer.
        model: ModernBERT encoder in evaluation mode.
    """

    print(f"Loading encoder: {MODEL_NAME}")

    # Load the tokenizer and pretrained encoder.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(MODEL_NAME)

    # Move the encoder to the selected device and disable training behaviour.
    model = model.to(DEVICE)
    model.eval()

    return tokenizer, model


# ============================================================
# 4. EXTRACT SENTENCE EMBEDDINGS
# ============================================================

# Disable gradient calculations because the encoder is not trained here.
@torch.no_grad()
def embed(texts, tokenizer, model, batch_size=DEFAULT_BATCH_SIZE):
    """
    Convert sentences into ModernBERT embeddings.

    Each sentence is tokenized and passed through ModernBERT.

    Mean pooling is applied over the real tokens only.
    Padding tokens are excluded using the attention mask.

    This is the same embedding approach used during training.

    Args:
        texts: List of Swedish sentences.
        tokenizer: ModernBERT tokenizer.
        model: Pretrained ModernBERT encoder.
        batch_size: Number of sentences processed per batch.

    Returns:
        NumPy array containing one embedding per sentence.
    """

    # Validate the input before starting embedding extraction.
    if not texts:
        raise ValueError("No sentences were provided for embedding.")

    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")

    embeddings = []

    # Tokenize each batch and pad sentences to equal length.
    def collate(batch):
        return tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

    # Divide the input sentences into manageable batches.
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
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden_states = outputs.last_hidden_state.float()

        # Expand the attention mask to match embedding dimensions.
        mask = attention_mask.unsqueeze(-1).float()

        # Mean pooling over non-padding tokens.
        sentence_embeddings = (
            (hidden_states * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1e-9)
        )

        # Store embeddings on the CPU to reduce GPU memory usage.
        embeddings.append(
            sentence_embeddings.cpu()
        )

    # Combine all batches into one NumPy array.
    return torch.cat(embeddings, dim=0).numpy()


# ============================================================
# 5. LOAD INPUT DATA
# ============================================================

def load_input(path):
    """
    Read and validate a JSONL input file.

    Expected format:
        {"id": 1, "text": "Swedish sentence."}

    Returns:
        List of validated input dictionaries.
    """

    path = Path(path)

    # Ensure that the specified input file exists.
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    rows = []

    # Read the JSONL file one record at a time.
    with open(path, "r", encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            # Ignore empty lines.
            if not line.strip():
                continue

            # Parse each line as an individual JSON object.
            try:
                row = json.loads(line)

            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}."
                ) from error

            # Every record must have an identifier.
            if "id" not in row:
                raise ValueError(
                    f"Missing 'id' at line {line_number}."
                )

            # Ensure that the sentence is represented as a string.
            if not isinstance(row.get("text"), str):
                raise ValueError(
                    f"Missing or invalid 'text' at line {line_number}."
                )

            # Reject sentences containing only whitespace.
            if not row["text"].strip():
                raise ValueError(
                    f"Empty sentence at line {line_number}."
                )

            # Store only the identifier and validated sentence.
            rows.append({
                "id": row["id"],
                "text": row["text"].strip()
            })

    # Prevent prediction from running on an empty dataset.
    if not rows:
        raise ValueError("The input file contains no valid sentences.")

    return rows


# ============================================================
# 6. MAIN PREDICTION FUNCTION
# ============================================================

def predict(input_path, output_path, model_path, batch_size):
    """
    Generate grammaticality predictions.

    The saved ScaLA pipeline already contains:
        StandardScaler -> SVR

    Therefore, embeddings must be passed directly to the
    loaded pipeline without additional preprocessing.
    """

    # --------------------------------------------------------
    # Load input sentences
    # --------------------------------------------------------

    print("\nLoading input data...")

    # Read and validate the input JSONL file.
    rows = load_input(input_path)

    # Extract the sentences while preserving their original order.
    texts = [
        row["text"]
        for row in rows
    ]

    print(f"Loaded sentences: {len(texts)}")

    # --------------------------------------------------------
    # Load ModernBERT
    # --------------------------------------------------------

    # Initialize the tokenizer and frozen encoder.
    tokenizer, encoder = load_encoder()

    # --------------------------------------------------------
    # Extract embeddings
    # --------------------------------------------------------

    print("\nExtracting sentence embeddings...")

    # Convert sentences into the same embeddings used during training.
    embeddings = embed(
        texts,
        tokenizer,
        encoder,
        batch_size=batch_size
    )

    print(f"Embedding shape: {embeddings.shape}")

    # --------------------------------------------------------
    # Load trained ScaLA regression pipeline
    # --------------------------------------------------------

    # Resolve relative model paths from the script directory.
    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parent / model_path

    # Ensure that training has produced the requested model.
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run train_scala.py before prediction."
        )

    print(f"\nLoading trained model: {model_path.name}")

    # Load the complete pipeline, including StandardScaler and SVR.
    regressor = joblib.load(model_path)

    # --------------------------------------------------------
    # Generate predictions
    # --------------------------------------------------------

    print("\nPredicting grammaticality scores...")

    # Predict a continuous grammaticality score for each sentence.
    predictions = regressor.predict(embeddings)

    # SVR is a regression model and can produce values
    # outside the intended grammaticality score range.
    # Restrict all predictions to the interval [0, 1].
    predictions = np.clip(predictions, 0.0, 1.0)

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    output_path = Path(output_path)

    # Create the output directory if it does not already exist.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write one prediction record per line in JSONL format.
    with open(output_path, "w", encoding="utf-8") as file:

        # Preserve the original IDs when pairing sentences with scores.
        for row, score in zip(rows, predictions):

            result = {
                "id": row["id"],
                "score": float(score)
            }

            # Convert the prediction to a JSON-compatible record.
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    print("\nPrediction completed.")
    print(f"Predictions saved to: {output_path}")
    print(f"Number of predictions: {len(predictions)}")


# ============================================================
# 7. COMMAND-LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    # Define the command-line arguments for prediction.
    parser = argparse.ArgumentParser(
        description="Predict Swedish grammaticality using ScaLA."
    )

    # Input JSONL file containing sentence IDs and text.
    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL file containing id and text."
    )

    # Destination for the generated prediction JSONL file.
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL file containing id and score."
    )

    # Allow a custom trained model path.
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Path to the trained ScaLA SVR pipeline."
    )

    # Allow the batch size to be adjusted from the command line.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of sentences processed per batch."
    )

    # Parse the supplied command-line arguments.
    args = parser.parse_args()

    # Start the prediction pipeline using the provided arguments.
    predict(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        batch_size=args.batch_size
    )
