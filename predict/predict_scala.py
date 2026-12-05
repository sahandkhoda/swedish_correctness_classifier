
"""
Swedish Grammaticality Prediction - ScaLA

Loads a trained SVR model and predicts grammaticality scores
for Swedish sentences.

Pipeline:
    1. Read sentences from a JSONL file.
    2. Load the pretrained ModernBERT encoder.
    3. Extract sentence embeddings.
    4. Load the trained ScaLA SVR pipeline.
    5. Predict continuous grammaticality scores.
    6. Clip scores to the range [0, 1].
    7. Convert scores into binary predictions using the
       same threshold as training.
    8. Save predictions as JSONL.

Score interpretation:
    0.0 = Incorrect
    1.0 = Correct

Classification threshold:
    Score >= 0.5 = Correct
    Score <  0.5 = Incorrect

The corruption_type field is not required during prediction.
It is metadata from the training dataset, not a model feature.
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path    # file and directory path handling
import numpy as np          # numerical operations and array handling
import json                 # JSONL input and output handling
import argparse             # command-line arguments

import torch                # neural network operations
import joblib               # loading the trained SVR pipeline

from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModel
)

from utils.directories import (
    ROOT_DIR                # root directory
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
DEFAULT_MODEL = ROOT_DIR / "svr" / "svr.joblib_scala"

# Keep these settings consistent with training.
MAX_LENGTH = 128

# Numerical score limits.
MIN_SCORE = 0.0
MAX_SCORE = 1.0

# Binary classification threshold for ROC-AUC evaluation.
SCORE_THRESHOLD = 0.5

# Embedding extraction configuration.
# Balances processing speed and memory usage.
# Improves GPU utilization by processing multiple sentences simultaneously.
BATCH_SIZE = 16

# These are the fields required to train the model.
# corruption_type is intentionally NOT required because
# it is nullable and is not used as a model input.
REQUIRED_FIELDS = ("text", "label")


# ============================================================
# 3. LOAD MODERNBERT
# ============================================================

def load_encoder():
    """
    Load the pretrained ModernBERT tokenizer and encoder.

    The tokenizer converts Swedish sentences into tokens.

    The encoder is used as a frozen feature extractor to
    generate contextual representations. Its weights are 
    not updated during prediction. Keeping the encoder 
    frozen makes training considerably faster and 
    preserves the existing prediction pipeline.


    Returns:
        tokenizer: ModernBERT tokenizer.
        model: ModernBERT encoder in evaluation mode.
    """

    print(f"Loading encoder: {MODEL_NAME}")

    # Load the tokenizer and pretrained encoder.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model = AutoModel.from_pretrained(MODEL_NAME)

    # Move the encoder to the selected device and disable
    # training behaviour.
    model = model.to(DEVICE)
    model.eval()

    return tokenizer, model


# ============================================================
# 4. EXTRACT SENTENCE EMBEDDINGS
# ============================================================

# Disable gradient calculations because the encoder is frozen.
@torch.no_grad()
def embed(texts, tokenizer, model, batch_size=BATCH_SIZE):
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
    identifiers = set()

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
            text = row["text"].strip()

            if not text:
                raise ValueError(
                    f"Empty sentence at line {line_number}."
                )

            # Convert IDs to strings for consistent matching.
            identifier = str(row["id"])

            # Prevent duplicate IDs from causing ambiguous predictions.
            if identifier in identifiers:
                raise ValueError(
                    f"Duplicate ID at line {line_number}: {identifier}"
                )

            identifiers.add(identifier)

            # Store only the identifier and validated sentence.
            rows.append({
                "id": identifier,
                "text": text
            })

    # Prevent prediction from running on an empty dataset.
    if not rows:
        raise ValueError(
            "The input file contains no valid sentences."
        )

    return rows


# ============================================================
# 6. MAIN PREDICTION FUNCTION
# ============================================================

def predict(input_path, output_path, model_path, batch_size=BATCH_SIZE):
    """
    Generate grammaticality predictions.

    The saved ScaLA pipeline already contains:
        StandardScaler -> SVR

    Therefore, embeddings must be passed directly to the
    loaded pipeline without additional preprocessing.

    Returns:
        Predictions are saved as JSONL.
    """

    # --------------------------------------------------------
    # Load input sentences
    # --------------------------------------------------------

    print("\nLoading input data...")

    # Read and validate the input JSONL file.
    rows = load_input(input_path)

    # Extract the sentences while preserving their original order.
    texts = [row["text"] for row in rows]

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
        batch_size
    )

    print(f"Embedding shape: {embeddings.shape}")

    # --------------------------------------------------------
    # Load trained ScaLA regression pipeline
    # --------------------------------------------------------

    # Resolve relative model paths from the script directory.
    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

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

    # SVR is a regression model and can produce values outside
    # the intended grammaticality score range.
    # Restrict all predictions to the interval [0, 1].
    predictions = np.clip(
        predictions,
        MIN_SCORE,
        MAX_SCORE
    )

    # --------------------------------------------------------
    # Convert scores into binary classifications
    # --------------------------------------------------------

    # Apply the same threshold used during training.
    predicted_labels = np.where(
        predictions >= SCORE_THRESHOLD,
        "correct",
        "incorrect"
    )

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
        for row, score, label in zip(
            rows,
            predictions,
            predicted_labels
        ):

            result = {
                "id": row["id"],
                "score": float(score),
                "predicted_label": str(label)
            }

            # Convert the prediction to a JSON-compatible record.
            file.write(
                json.dumps(result, ensure_ascii=False) + "\n"
            )

    print("\nPrediction completed.")
    print(f"Predictions saved to: {output_path}")
    print(f"Number of predictions: {len(predictions)}")

    # Display the predicted class distribution.
    print(
        f"Predicted correct: "
        f"{np.sum(predicted_labels == 'correct')}"
    )

    print(
        f"Predicted incorrect: "
        f"{np.sum(predicted_labels == 'incorrect')}"
    )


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
        help="Output JSONL file containing id, score and predicted_label."
    )

    # Allow a custom trained model path.
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the trained ScaLA SVR pipeline."
    )

    # Allow the batch size to be adjusted from the command line.
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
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


def predict_texts(texts, model_path=DEFAULT_MODEL, batch_size=BATCH_SIZE):
    """
    Generate grammaticality scores directly from a list of sentences.

    Returns:
        NumPy array containing predicted scores in [0, 1].
    """

    # Load ModernBERT
    tokenizer, encoder = load_encoder()

    # Extract sentence embeddings
    embeddings = embed(
        texts,
        tokenizer,
        encoder,
        batch_size
    )

    # Load trained SVR pipeline
    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}"
        )

    regressor = joblib.load(model_path)

    # Generate predictions
    predictions = regressor.predict(embeddings)

    # Restrict scores to [0, 1]
    predictions = np.clip(
        predictions,
        MIN_SCORE,
        MAX_SCORE
    )

    return predictions
