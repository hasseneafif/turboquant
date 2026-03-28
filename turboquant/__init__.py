"""TurboQuant — faithful implementation of Google's ICLR 2026 vector compression.

Implements the full two-stage algorithm:
  Stage 1 (PolarQuant): random rotation + Lloyd-Max quantization for Beta distribution
  Stage 2 (QJL): 1-bit residual correction via Quantized Johnson-Lindenstrauss

Usage::

    import numpy as np
    from turboquant import compress, search

    embeddings = np.random.randn(1000, 1536).astype(np.float32)
    compressed = compress(embeddings, bits=4)

    query = np.random.randn(1536).astype(np.float32)
    indices, scores = search(compressed, query, top_k=10)

    # Save / load
    compressed.save("my_index.npz")
    from turboquant import CompressedVectors
    loaded = CompressedVectors.load("my_index.npz")
"""

from turboquant.compress import compress, TurboQuantCompressor
from turboquant.search import search, search_batch, brute_force_search, SearchIndex
from turboquant.types import CompressedVectors

__all__ = [
    "compress",
    "search",
    "search_batch",
    "brute_force_search",
    "CompressedVectors",
    "TurboQuantCompressor",
    "SearchIndex",
]
