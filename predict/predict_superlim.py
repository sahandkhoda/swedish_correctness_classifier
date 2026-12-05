
"""
Swedish Grammaticality Prediction - SuperLim

Loads a trained SVR model and predicts grammaticality scores
for Swedish sentences.

Pipeline:
    1. Read sentences from a JSONL file.
    2. Load pretrained ModernBERT.
    3. Extract sentence embeddings.
    4. Load the trained SuperLim SVR pipeline.
    5. Predict grammaticality scores.
    6. Clip scores to [0, 1].
    7. Convert scores into binary predictions.
    8. Save predictions as JSONL.

Input:
    {"id": 1, "text": "Swedish sentence."}

Output:
    {"id": 1, "score": 0.85, "predicted_label": "correct"}

Score interpretation:
    0.0 = Incorrect
    1.0 = Correct

Classification threshold:
    Score >= 0.5 = Correct
    Score <  0.5 = Incorrect

The original SuperLim metadata is not required during prediction.
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path    # file and directory path handling
import numpy as np          # numerical operations and array handling
import json                 # for JSON files handling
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

# Same pretrained encoder used during SuperLim training.
MODEL_NAME = "AI-Sweden-Models/ModernBERT-large"

ROOT_DIR = Path(__file__).resolve().parent

# Use GPU when available; otherwise use CPU.
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Default model produced by train_superlim.py.
DEFAULT_MODEL = ROOT_DIR / "svr.joblib_superlim"

# Keep these settings consistent with training.
MAX_LENGTH = 128
DEFAULT_BATCH_SIZE = 16

# Same classification threshold used during training.
SCORE_THRESHOLD = 0.5

# Numerical score limits.
MIN_SCORE = 0.0
MAX_SCORE = 1.0


# ============================================================
# 3. LOAD MODERNBERT
# ============================================================

def load_encoder():
    """
    Load the pretrained ModernBERT tokenizer and encoder.

    ModernBERT is used as a frozen feature extractor.
    Its weights are not updated during prediction.

    Returns:
        tokenizer: ModernBERT tokenizer.
        model: ModernBERT encoder in evaluation mode.
    """

    print(f"Loading encoder: {MODEL_NAME}")

    # Load the tokenizer and pretrained encoder.
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    model = AutoModel.from_pretrained(
        MODEL_NAME
    )

    # Move the encoder to the selected device and disable training behaviour.
    model = model.to(DEVICE)

    model.eval()

    return tokenizer, model


# ============================================================
# 4. EXTRACT SENTENCE EMBEDDINGS
# ============================================================

# Disable gradient calculations because the encoder is frozen.
@torch.inference_mode()
def embed(
    texts,
    tokenizer,
    encoder,
    batch_size=DEFAULT_BATCH_SIZE
):
    """
    Convert sentences into fixed-size ModernBERT embeddings.

    Each sentence is tokenized and passed through ModernBERT.

    Mean pooling is applied over real tokens only.
    Padding tokens are excluded using the attention mask.

    This implementation must remain consistent with training.

    Args:
        texts: List of Swedish sentences.
        tokenizer: ModernBERT tokenizer.
        encoder: Pretrained ModernBERT encoder.
        batch_size: Number of sentences processed per batch.

    Returns:
        NumPy array containing one embedding per sentence.
    """

    # Validate the input before starting embedding extraction.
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

    # Divide the input sentences into manageable batches.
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

        # Mean pooling over non-padding tokens.
        sentence_embeddings = (
            summed_embeddings / token_counts
        )

        # Store embeddings on the CPU to reduce GPU memory usage.
        embeddings.append(
            sentence_embeddings.cpu().numpy()
        )

    # Combine all batches into one NumPy array.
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

    Returns:
        List of validated input dictionaries.
    """

    path = Path(path)

    # Ensure that the specified input file exists.
    if not path.is_file():
        raise FileNotFoundError(
            f"Input file not found: {path}"
        )

    rows = []

    seen_ids = set()

    # Read the JSONL file one record at a time.
    with open(
        path,
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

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

            if not isinstance(row, dict):
                raise ValueError(
                    f"Expected a JSON object at line {line_number}."
                )

            # Every record must contain an ID and sentence.
            if "id" not in row or "text" not in row:
                raise ValueError(
                    f"Missing id or text at line {line_number}."
                )

            # Convert IDs to strings for consistent matching.
            identifier = str(row["id"])

            # Prevent duplicate IDs from causing ambiguous predictions.
            if identifier in seen_ids:
                raise ValueError(
                    f"Duplicate ID at line {line_number}: "
                    f"{identifier}"
                )

            # Validate the sentence.
            sentence = row["text"]

            if (
                not isinstance(sentence, str)
                or not sentence.strip()
            ):
                raise ValueError(
                    f"Invalid sentence at line {line_number}."
                )

            seen_ids.add(identifier)

            # Store the validated identifier and sentence.
            rows.append({
                "id": identifier,
                "text": sentence.strip()
            })

    # Prevent prediction from running on an empty dataset.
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

    Continuous scores are also converted into binary labels
    using the same threshold as training.
    """

    # --------------------------------------------------------
    # Load input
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

    print(f"Using device: {DEVICE}")

    # --------------------------------------------------------
    # Load ModernBERT
    # --------------------------------------------------------

    print("\nLoading ModernBERT...")

    # Initialize the tokenizer and frozen encoder.
    tokenizer, encoder = load_encoder()

    # --------------------------------------------------------
    # Extract embeddings
    # --------------------------------------------------------

    print("\nExtracting embeddings...")

    # Convert sentences into the same embeddings used during training.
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

    # Resolve relative model paths from the script directory.
    model_path = Path(model_path)

    if not model_path.is_absolute():
        model_path = ROOT_DIR / model_path

    # Ensure that training has produced the requested model.
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}\n"
            "Run train_superlim.py first."
        )

    print(f"\nLoading trained model: {model_path}")

    # Load the complete pipeline, including StandardScaler and SVR.
    regressor = joblib.load(model_path)

    # --------------------------------------------------------
    # Generate scores
    # --------------------------------------------------------

    print("\nGenerating predictions...")

    # Predict a continuous grammaticality score for each sentence.
    scores = regressor.predict(
        embeddings
    )

    # SVR can produce values outside [0, 1].
    # Restrict all predictions to the intended score interval.
    scores = np.clip(
        scores,
        MIN_SCORE,
        MAX_SCORE
    )

    # --------------------------------------------------------
    # Convert scores into binary classifications
    # --------------------------------------------------------

    # Apply the same classification threshold used during training.
    predicted_labels = np.where(
        scores >= SCORE_THRESHOLD,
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
    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        # Preserve the original IDs when pairing sentences with scores.
        for row, score, label in zip(
            rows,
            scores,
            predicted_labels
        ):

            result = {
                "id": row["id"],
                "score": float(score),
                "predicted_label": str(label)
            }

            # Convert the prediction to a JSON-compatible record.
            file.write(
                json.dumps(
                    result,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\nPrediction completed.")

    print(f"Predictions saved to: {output_path}")

    print(f"Processed sentences: {len(scores)}")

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

    # Define command-line arguments for prediction.
    parser = argparse.ArgumentParser(
        description="Predict Swedish grammaticality using SuperLim."
    )

    # Input JSONL containing sentence IDs and text.
    parser.add_argument(
        "--input",
        required=True,
        help="Input JSONL containing id and text."
    )

    # Destination for the generated prediction JSONL file.
    parser.add_argument(
        "--output",
        required=True,
        help="Output JSONL containing id, score and predicted_label."
    )

    # Allow a custom trained model path.
    parser.add_argument(
        "--model",
        default=str(DEFAULT_MODEL),
        help="Path to the trained SuperLim SVR pipeline."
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

    # Validate the batch size before starting prediction.
    if args.batch_size < 1:
        parser.error(
            "--batch-size must be at least 1."
        )

    # Start the prediction pipeline using the supplied arguments.
    predict(
        input_path=args.input,
        output_path=args.output,
        model_path=args.model,
        batch_size=args.batch_size
    )
