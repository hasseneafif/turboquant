"""Search against TurboQuant-compressed vectors.

Implements *asymmetric* search: the query is kept at full precision
(after rotation), and inner products are estimated directly from the
compressed indices + QJL sign bits — no full decompression needed.
"""

from __future__ import annotations

import numpy as np

from turboquant.packing import unpack_indices, unpack_signs
from turboquant.qjl import generate_qjl_matrix, qjl_correction_scores
from turboquant.rotation import generate_rotation
from turboquant.types import CompressedVectors


# ---------------------------------------------------------------------------
# Pre-computed search index — unpacks once, searches many times
# ---------------------------------------------------------------------------

class SearchIndex:
    """Pre-computed search state for fast repeated queries.

    Unpacks indices, signs, and caches rotation/QJL matrices once.
    Use this when you expect multiple queries against the same index.
    """

    def __init__(self, compressed: CompressedVectors) -> None:
        self.compressed = compressed
        n = compressed.n_vectors
        dim = compressed.dim
        pq_bits = compressed.polarquant_bits

        # Generate matrices (no caching — raw performance)
        self.rotation = generate_rotation(dim, compressed.rotation_seed)
        self.qjl_matrix = generate_qjl_matrix(dim, compressed.qjl_dim, compressed.qjl_seed)

        # Unpack indices once → pre-compute quantized vectors
        all_indices = unpack_indices(compressed.packed_indices, pq_bits, n * dim)
        self.db_quantized = compressed.codebook[all_indices.reshape(n, dim)]  # (n, dim) float32

        # Unpack QJL signs once → (n, qjl_dim) int8
        all_signs = unpack_signs(compressed.packed_qjl_signs, n * compressed.qjl_dim)
        self.signs = all_signs.reshape(n, compressed.qjl_dim).astype(np.float32)

        # Pre-compute the QJL scaling factor per vector
        self.qjl_scale = (
            compressed.residual_norms
            * np.float32(np.sqrt(np.pi / 2.0))
            / np.float32(compressed.qjl_dim)
        )  # (n,)

    def search(self, query: np.ndarray, top_k: int = 10) -> tuple[np.ndarray, np.ndarray]:
        """Fast search using pre-computed state."""
        query = query.astype(np.float32).ravel()
        c = self.compressed
        n = c.n_vectors
        top_k = min(top_k, n)

        q_norm = np.linalg.norm(query)
        if q_norm < 1e-10:
            return np.zeros(top_k, dtype=np.intp), np.zeros(top_k, dtype=np.float32)
        q_rot = (self.rotation @ (query / q_norm)).astype(np.float32)

        # Stage 1: asymmetric inner product from codebook
        stage1 = self.db_quantized @ q_rot  # (n,)

        # Stage 2: QJL correction (pre-unpacked signs)
        q_proj = self.qjl_matrix @ q_rot  # (qjl_dim,)
        correction = self.qjl_scale * (self.signs @ q_proj)  # (n,)

        # Combined
        scores = c.norms * (stage1 + correction) * q_norm

        if top_k >= n:
            order = np.argsort(-scores)
        else:
            part_idx = np.argpartition(-scores, top_k)[:top_k]
            order = part_idx[np.argsort(-scores[part_idx])]

        return order, scores[order]


# ---------------------------------------------------------------------------
# Convenience function (caches matrices, but re-unpacks per call)
# ---------------------------------------------------------------------------

def search(
    compressed: CompressedVectors,
    query: np.ndarray,
    top_k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Search compressed vectors for nearest neighbours of *query*.

    Uses the two-stage asymmetric estimator from the TurboQuant paper:
        score_i = ||x_i|| * [ <c_i, q_rot> + qjl_correction_i ]

    For repeated queries against the same index, use :class:`SearchIndex`
    instead — it pre-unpacks indices and signs for much faster searches.

    Parameters
    ----------
    compressed : CompressedVectors
        Compressed database produced by :func:`turboquant.compress`.
    query : np.ndarray
        Single query vector, shape ``(dim,)``, float32.
    top_k : int
        Number of results to return.

    Returns
    -------
    indices : np.ndarray
        Indices of top-k nearest vectors (descending score).
    scores : np.ndarray
        Corresponding inner-product scores.
    """
    query = query.astype(np.float32).ravel()
    dim = compressed.dim
    n = compressed.n_vectors
    top_k = min(top_k, n)
    pq_bits = compressed.polarquant_bits

    # ── Rotate query ────────────────────────────────────────────────
    R = generate_rotation(dim, compressed.rotation_seed)
    q_norm = np.linalg.norm(query)
    if q_norm < 1e-10:
        return np.zeros(top_k, dtype=np.intp), np.zeros(top_k, dtype=np.float32)
    q_rot = (R @ (query / q_norm)).astype(np.float32)

    # ── Stage 1 scores (asymmetric: codebook lookup, no full decompress) ──
    all_indices = unpack_indices(compressed.packed_indices, pq_bits, n * dim)
    all_indices = all_indices.reshape(n, dim)
    db_quantized = compressed.codebook[all_indices]        # (n, dim) float32
    stage1 = db_quantized @ q_rot                          # (n,)

    # ── Stage 2 QJL correction ──────────────────────────────────────
    G = generate_qjl_matrix(dim, compressed.qjl_dim, compressed.qjl_seed)
    correction = qjl_correction_scores(
        q_rot, compressed.packed_qjl_signs,
        G, compressed.residual_norms, n, compressed.qjl_dim,
    )

    # ── Combined score ──────────────────────────────────────────────
    scores = compressed.norms * (stage1 + correction) * q_norm

    # ── Top-k ───────────────────────────────────────────────────────
    if top_k >= n:
        order = np.argsort(-scores)
    else:
        part_idx = np.argpartition(-scores, top_k)[:top_k]
        order = part_idx[np.argsort(-scores[part_idx])]

    return order, scores[order]


def search_batch(
    compressed: CompressedVectors,
    queries: np.ndarray,
    top_k: int = 10,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Batch search — builds a :class:`SearchIndex` once, then queries it.

    Parameters
    ----------
    compressed : CompressedVectors
        Compressed database.
    queries : np.ndarray
        Shape ``(n_queries, dim)``, float32.
    top_k : int
        Results per query.

    Returns
    -------
    list of (indices, scores) tuples, one per query.
    """
    idx = SearchIndex(compressed)
    return [idx.search(q, top_k) for q in queries]


# ---------------------------------------------------------------------------
# Exact brute-force search (ground truth for recall measurement)
# ---------------------------------------------------------------------------

def brute_force_search(
    vectors: np.ndarray,
    query: np.ndarray,
    top_k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact brute-force inner-product search (ground truth).

    Parameters
    ----------
    vectors : np.ndarray
        Shape ``(n, dim)``, the original uncompressed embeddings.
    query : np.ndarray
        Shape ``(dim,)``.
    top_k : int
        Number of results.

    Returns
    -------
    indices : np.ndarray
        Top-k indices by inner product.
    scores : np.ndarray
        Corresponding scores.
    """
    query = query.astype(np.float32).ravel()
    scores = vectors.astype(np.float32) @ query  # (n,)
    n = scores.shape[0]
    top_k = min(top_k, n)
    if top_k >= n:
        order = np.argsort(-scores)
    else:
        part_idx = np.argpartition(-scores, top_k)[:top_k]
        order = part_idx[np.argsort(-scores[part_idx])]
    return order, scores[order]
