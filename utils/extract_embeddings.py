"""
TEXT EMBEDDING EXTRACTION

This module contains shared functions for extracting
sentence embeddings using ModernBERT.

The encoder is used as a frozen feature extractor.

Only sentence text is passed to the encoder.
Labels and dataset-specific metadata are excluded.
"""


from predict.predict_scala import (
    BATCH_SIZE,
    embed
)


def extract_embeddings(rows, tokenizer, encoder, batch_size=BATCH_SIZE):
    """
    Convert sentences into numerical embeddings.

    Only the sentence text is passed to ModernBERT.

    Neither the label nor dataset-specific metadata is included.
    This ensures that the model learns from the language
    itself rather than relying on dataset metadata.

    Parameters:
        rows:
            List of dictionaries containing the dataset examples.

        tokenizer:
            ModernBERT tokenizer.

        encoder:
            Pretrained ModernBERT encoder.

        batch_size:
            Number of sentences processed simultaneously.

    Returns:
        Numerical sentence embeddings.
    """

    # Extract only the sentence text.
    texts = [row["text"] for row in rows]

    # Convert sentences into numerical embeddings.
    return embed(
        texts,
        tokenizer,
        encoder,
        batch_size
    )
