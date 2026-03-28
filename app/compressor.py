"""Compression wrappers for TurboQuant and FAISS PQ comparison."""

from __future__ import annotations

import time
from typing import Optional

import numpy as np

from turboquant import compress as tq_compress
from turboquant.types import CompressedVectors


def compress_turboquant(
    embeddings: np.ndarray, bits: int = 4, seed: int = 42,
) -> tuple[CompressedVectors, float]:
    """Compress with TurboQuant, return (compressed, time_ms)."""
    t0 = time.perf_counter()
    compressed = tq_compress(embeddings, bits=bits, seed=seed)
    elapsed = (time.perf_counter() - t0) * 1000
    return compressed, elapsed


def compress_faiss_pq(
    embeddings: np.ndarray, bits: int = 4,
) -> tuple[object, float] | tuple[None, float]:
    """Compress with FAISS Product Quantization for comparison.

    Tries to match TurboQuant's memory budget: for b total bits per
    coordinate, FAISS PQ uses m sub-vectors with nbits each, targeting
    similar compressed size.

    Returns (faiss_index, time_ms) or (None, 0) if FAISS not available.
    """
    try:
        import faiss
    except ImportError:
        return None, 0.0

    n, dim = embeddings.shape
    # Match memory budget: TurboQuant uses `bits` bits per coordinate.
    # FAISS PQ with m sub-quantizers, each with 2^nbits centroids, uses
    # m * nbits bits per vector.  Set m = dim // 8, nbits = 8 as default,
    # then total = (dim/8) * 8 = dim bits per vector.
    # For closer match: m sub-vectors of size sub_dim, each nbits bits.
    # Target: bits * dim total bits => m * nbits = bits * dim => m = bits * dim / nbits
    # With nbits=8: m = bits * dim / 8
    m = max(1, (bits * dim) // 8)
    # m must divide dim
    while dim % m != 0 and m > 1:
        m -= 1
    nbits = 8

    t0 = time.perf_counter()
    index = faiss.IndexPQ(dim, m, nbits)
    index.train(embeddings)
    index.add(embeddings)
    elapsed = (time.perf_counter() - t0) * 1000

    return index, elapsed


def faiss_memory_bytes(index: object, dim: int) -> int:
    """Estimate FAISS PQ index size in bytes."""
    try:
        import faiss
        if isinstance(index, faiss.IndexPQ):
            return index.sa_code_size() * index.ntotal
    except (ImportError, AttributeError):
        pass
    return 0
