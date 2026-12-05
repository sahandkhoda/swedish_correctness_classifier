
"""
MODERNBERT ENCODER AND EMBEDDING EXTRACTION

Shared functionality for loading ModernBERT and converting
sentences into numerical embeddings.

Used by both ScaLA and SuperLim.
"""

import torch

from torch.utils.data import DataLoader

from transformers import (
    AutoTokenizer,
    AutoModel
)

from config.common_config import (
    MODEL_NAME,
    MAX_LENGTH,
    BATCH_SIZE,
    DEVICE
)


# ============================================================
# 1. LOAD MODERNBERT
# ============================================================

def load_encoder():
    """
    Load the pretrained ModernBERT tokenizer and encoder.

    ModernBERT is used as a frozen feature extractor.

    Returns:
        tokenizer:
            Pretrained tokenizer.

        model:
            Encoder in evaluation mode.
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
# 2. EXTRACT SENTENCE EMBEDDINGS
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

    Mean pooling is applied over real tokens only.
    Padding tokens are excluded using the attention mask.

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
        NumPy array containing sentence embeddings.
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

    # --------------------------------------------------------
    # Tokenization
    # --------------------------------------------------------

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

    loader = DataLoader(
        texts,
        batch_size=batch_size,
        collate_fn=collate
    )

    embeddings = []

    # --------------------------------------------------------
    # Generate embeddings
    # --------------------------------------------------------

    for batch in loader:

        input_ids = batch["input_ids"].to(DEVICE)

        attention_mask = batch["attention_mask"].to(
            DEVICE
        )

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        hidden_states = outputs.last_hidden_state.float()

        mask = attention_mask.unsqueeze(-1).float()

        # Mean pooling over non-padding tokens.
        sentence_embeddings = (
            (hidden_states * mask).sum(dim=1)
            / mask.sum(dim=1).clamp(min=1e-9)
        )

        embeddings.append(
            sentence_embeddings.cpu()
        )

    # --------------------------------------------------------
    # Combine batches
    # --------------------------------------------------------

    return torch.cat(
        embeddings,
        dim=0
    ).numpy()
