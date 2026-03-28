"""Search across TurboQuant, FAISS PQ, and exact brute-force."""

from __future__ import annotations

import time

import numpy as np

from turboquant import SearchIndex, brute_force_search
from turboquant.types import CompressedVectors


def search_turboquant(
    compressed: CompressedVectors, query_embedding: np.ndarray, top_k: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """TurboQuant search — raw, no caching. Returns (indices, scores, time_ms)."""
    t0 = time.perf_counter()
    idx = SearchIndex(compressed)
    indices, scores = idx.search(query_embedding, top_k=top_k)
    elapsed = (time.perf_counter() - t0) * 1000
    return indices, scores, elapsed


def search_faiss(
    faiss_index, query_embedding: np.ndarray, top_k: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """FAISS PQ search. Returns (indices, scores, time_ms)."""
    q = query_embedding.reshape(1, -1).astype(np.float32)
    t0 = time.perf_counter()
    scores, indices = faiss_index.search(q, top_k)
    elapsed = (time.perf_counter() - t0) * 1000
    return indices[0], scores[0], elapsed


def search_exact(
    embeddings: np.ndarray, query_embedding: np.ndarray, top_k: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact brute-force search (ground truth). Returns (indices, scores, time_ms)."""
    t0 = time.perf_counter()
    indices, scores = brute_force_search(embeddings, query_embedding, top_k=top_k)
    elapsed = (time.perf_counter() - t0) * 1000
    return indices, scores, elapsed


def compute_recall(
    approx_indices: np.ndarray,
    exact_indices: np.ndarray,
) -> float:
    """Recall@K: fraction of exact top-K found by approximate method."""
    k = len(exact_indices)
    if k == 0:
        return 0.0
    return len(set(approx_indices.tolist()) & set(exact_indices.tolist())) / k
