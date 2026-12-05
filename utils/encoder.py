"""
MODERNBERT ENCODER AND EMBEDDING EXTRACTION

This module contains shared functionality for loading
ModernBERT and converting sentences into numerical embeddings.

The encoder is used as a frozen feature extractor.

It is shared between:
    - train_scala.py
    - predict_scala.py
    - evaluate_scala.py

Only sentence text is passed to the encoder.

Labels and dataset-specific metadata are excluded.
"""


# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import torch

from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModel
)

from utils.config import (
    MODEL_NAME,
    MAX_LENGTH,
    BATCH_SIZE,
    DEVICE
)


# ============================================================
# 2. LOAD MODERNBERT
# ============================================================

def load_encoder():
    """
    Load the pretrained ModernBERT tokenizer and encoder.

    The tokenizer converts sentences into tokens.

    The encoder generates contextual token representations.

    The encoder is not fine-tuned. It is used as a frozen
    feature extractor.

    Returns:
        tokenizer:
            Pretrained ModernBERT tokenizer.

        model:
            ModernBERT encoder in evaluation mode.
    """

    print(f"Loading encoder: {MODEL_NAME}")

    # Load the pretrained tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME
    )

    # Load the pretrained encoder.
    model = AutoModel.from_pretrained(
        MODEL_NAME
    )

    # Move the encoder to the selected device.
    model = model.to(DEVICE)

    # Disable training-specific behavior such as dropout.
    model.eval()

    return tokenizer, model


# ============================================================
# 3. EXTRACT SENTENCE EMBEDDINGS
# ============================================================

@torch.no_grad()
def embed(
    texts,
    tokenizer,
    model,
    batch_size=BATCH_SIZE
):
    """
    Convert sentences into ModernBERT embeddings.

    Each sentence is tokenized and passed through ModernBERT.

    Mean pooling is applied over the real tokens only.
    Padding tokens are excluded using the attention mask.

    This is the same embedding approach used during training
    and prediction.

    Parameters:
        texts:
            List of sentences.

        tokenizer:
            ModernBERT tokenizer.

        model:
            Pretrained ModernBERT encoder.

        batch_size:
            Number of sentences processed simultaneously.

    Returns:
        NumPy array containing one embedding per sentence.
    """

    # --------------------------------------------------------
    # Validate inputs
    # --------------------------------------------------------

    if not texts:
        raise ValueError(
            "No sentences were provided for embedding."
        )

    if batch_size < 1:
        raise ValueError(
            "Batch size must be at least 1."
        )

    # Store embeddings from each batch.
    embeddings = []

    # --------------------------------------------------------
    # Tokenization
    # --------------------------------------------------------

    # Tokenize each batch and pad sentences to equal length.
    def collate(batch):

        return tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

    # --------------------------------------------------------
    # Create batches
    # --------------------------------------------------------

    # Divide the input sentences into manageable batches.
    loader = DataLoader(
        texts,
        batch_size=batch_size,
        collate_fn=collate
    )

    # --------------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------------

    for batch in loader:

        # Move tokenized inputs to the selected device.
        input_ids = batch["input_ids"].to(DEVICE)

        attention_mask = batch["attention_mask"].to(
            DEVICE
        )

        # Extract contextual token representations.
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden_states = outputs.last_hidden_state.float()

        # Expand the attention mask to match the
        # embedding dimensions.
        mask = attention_mask.unsqueeze(-1).float()

        # Mean pooling over non-padding tokens.
        sentence_embeddings = (
            (hidden_states * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1e-9)
        )

        # Store embeddings on CPU to reduce GPU memory usage.
        embeddings.append(
            sentence_embeddings.cpu()
        )

    # --------------------------------------------------------
    # Combine batches
    # --------------------------------------------------------

    # Combine all batches into one NumPy array.
    return torch.cat(
        embeddings,
        dim=0
    ).numpy()
