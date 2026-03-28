"""Main compression entry point — orchestrates PolarQuant + QJL."""

from __future__ import annotations

from typing import Optional

import numpy as np

from turboquant.codebook import lloyd_max_beta, quantize
from turboquant.packing import pack_indices, pack_signs
from turboquant.qjl import compute_qjl_signs, generate_qjl_matrix
from turboquant.rotation import generate_rotation, rotate
from turboquant.types import CompressedVectors


def compress(
    vectors: np.ndarray,
    bits: int = 4,
    seed: int = 42,
    qjl_dim: Optional[int] = None,
) -> CompressedVectors:
    """Compress vectors using the full TurboQuant algorithm.

    Parameters
    ----------
    vectors : np.ndarray
        Shape ``(n, dim)``, float32 input embeddings.
    bits : int
        Total bits per coordinate (2, 3, or 4).  PolarQuant uses
        ``bits - 1`` bits; QJL uses 1 bit.
    seed : int
        Random seed for rotation matrix and QJL projection.
    qjl_dim : int, optional
        QJL projection dimension.  Defaults to ``dim`` (best quality).
        Reduce for speed/memory tradeoff.

    Returns
    -------
    CompressedVectors
        Fully compressed representation with packed indices + QJL signs.
    """
    if vectors.ndim != 2:
        raise ValueError(f"Expected 2-D array, got {vectors.ndim}-D")
    if bits < 2 or bits > 8:
        raise ValueError(f"bits must be 2-8, got {bits}")

    vectors = vectors.astype(np.float32)
    n, dim = vectors.shape
    pq_bits = bits - 1  # bits for PolarQuant stage
    if qjl_dim is None:
        qjl_dim = dim
    qjl_seed = seed + 1

    # ── Stage 1: PolarQuant ────────────────────────────────────────────

    # 1a. Extract norms and normalise
    norms = np.linalg.norm(vectors, axis=1).astype(np.float32)
    safe_norms = np.maximum(norms, 1e-10)
    unit = vectors / safe_norms[:, np.newaxis]

    # 1b. Random orthogonal rotation
    R = generate_rotation(dim, seed)
    rotated = rotate(unit, R)  # (n, dim)

    # 1c. Lloyd-Max codebook for Beta distribution
    centroids, boundaries = lloyd_max_beta(dim, pq_bits)

    # 1d. Quantize each coordinate
    indices = quantize(rotated, boundaries)              # (n, dim) uint8
    reconstructed = centroids[indices].astype(np.float32)  # (n, dim)

    # ── Stage 2: QJL 1-bit residual correction ─────────────────────────

    residuals = rotated - reconstructed                    # (n, dim)
    residual_norms = np.linalg.norm(residuals, axis=1).astype(np.float32)
    G = generate_qjl_matrix(dim, qjl_dim, qjl_seed)
    signs = compute_qjl_signs(residuals, G)                # (n, qjl_dim) int8

    # ── Pack everything ────────────────────────────────────────────────

    packed_idx = pack_indices(indices.ravel(), pq_bits)
    packed_sgn = pack_signs(signs.ravel())

    return CompressedVectors(
        packed_indices=packed_idx,
        norms=norms,
        residual_norms=residual_norms,
        packed_qjl_signs=packed_sgn,
        codebook=centroids.astype(np.float32),
        dim=dim,
        bits=bits,
        n_vectors=n,
        qjl_dim=qjl_dim,
        rotation_seed=seed,
        qjl_seed=qjl_seed,
    )


class TurboQuantCompressor:
    """Stateful compressor that pre-computes rotation, codebook, and QJL matrix.

    Use this when compressing multiple batches into the same index so
    that the expensive setup (rotation matrix, codebook, QJL matrix) is
    done only once.
    """

    def __init__(
        self,
        dim: int,
        bits: int = 4,
        seed: int = 42,
        qjl_dim: Optional[int] = None,
    ) -> None:
        self.dim = dim
        self.bits = bits
        self.seed = seed
        self.pq_bits = bits - 1
        self.qjl_dim = qjl_dim or dim
        self.qjl_seed = seed + 1

        self.rotation = generate_rotation(dim, seed)
        self.centroids, self.boundaries = lloyd_max_beta(dim, self.pq_bits)
        self.qjl_matrix = generate_qjl_matrix(dim, self.qjl_dim, self.qjl_seed)

    def compress(self, vectors: np.ndarray) -> CompressedVectors:
        """Compress a batch of vectors using pre-computed state."""
        vectors = vectors.astype(np.float32)
        n, dim = vectors.shape
        if dim != self.dim:
            raise ValueError(f"Expected dim={self.dim}, got {dim}")

        # Stage 1
        norms = np.linalg.norm(vectors, axis=1).astype(np.float32)
        safe_norms = np.maximum(norms, 1e-10)
        unit = vectors / safe_norms[:, np.newaxis]
        rotated = rotate(unit, self.rotation)
        indices = quantize(rotated, self.boundaries)
        reconstructed = self.centroids[indices].astype(np.float32)

        # Stage 2
        residuals = rotated - reconstructed
        residual_norms = np.linalg.norm(residuals, axis=1).astype(np.float32)
        signs = compute_qjl_signs(residuals, self.qjl_matrix)

        # Pack
        packed_idx = pack_indices(indices.ravel(), self.pq_bits)
        packed_sgn = pack_signs(signs.ravel())

        return CompressedVectors(
            packed_indices=packed_idx,
            norms=norms,
            residual_norms=residual_norms,
            packed_qjl_signs=packed_sgn,
            codebook=self.centroids.astype(np.float32),
            dim=self.dim,
            bits=self.bits,
            n_vectors=n,
            qjl_dim=self.qjl_dim,
            rotation_seed=self.seed,
            qjl_seed=self.qjl_seed,
        )
