"""OpenAI embedding calls."""

from __future__ import annotations

import numpy as np
import openai


EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 2048  # max texts per API call


async def embed_texts(texts: list[str], api_key: str) -> np.ndarray:
    """Embed texts using OpenAI's text-embedding-3-small.

    Batches requests at 2048 texts per call to stay within limits.
    Returns float32 array of shape (len(texts), 1536).
    """
    client = openai.AsyncOpenAI(api_key=api_key)
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i : i + BATCH_SIZE]
        response = await client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=batch,
        )
        # Sort by index to maintain order
        sorted_data = sorted(response.data, key=lambda e: e.index)
        all_embeddings.extend([e.embedding for e in sorted_data])

    return np.array(all_embeddings, dtype=np.float32)
