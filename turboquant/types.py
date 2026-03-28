"""Core data types for TurboQuant vector compression."""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Optional

import numpy as np


@dataclasses.dataclass
class CompressedVectors:
    """Compressed vector collection produced by TurboQuant.

    Stores bit-packed PolarQuant indices, norms, QJL sign bits,
    and all metadata needed to reconstruct or search without the
    original vectors.
    """

    packed_indices: np.ndarray    # uint8, bit-packed quantization indices
    norms: np.ndarray             # float32, (n_vectors,)
    residual_norms: np.ndarray    # float32, (n_vectors,) — needed for unbiased QJL correction
    packed_qjl_signs: np.ndarray  # uint8, bit-packed QJL sign bits
    codebook: np.ndarray          # float32, (2^(bits-1),) centroids
    dim: int
    bits: int                     # total bits per coordinate (b-1 PolarQuant + 1 QJL)
    n_vectors: int
    qjl_dim: int                  # projection dimension for QJL
    rotation_seed: int
    qjl_seed: int

    # --- memory reporting ---------------------------------------------------

    @property
    def polarquant_bits(self) -> int:
        """Bits used by PolarQuant stage (total bits - 1 for QJL)."""
        return self.bits - 1

    @property
    def index_bytes(self) -> int:
        """Packed size of quantization indices in bytes."""
        total_bits = self.n_vectors * self.dim * self.polarquant_bits
        return (total_bits + 7) // 8

    @property
    def qjl_bytes(self) -> int:
        """Packed size of QJL sign bits in bytes."""
        total_bits = self.n_vectors * self.qjl_dim
        return (total_bits + 7) // 8

    @property
    def norm_bytes(self) -> int:
        # norms + residual_norms, both float32
        return self.n_vectors * 4 * 2

    @property
    def compressed_bytes(self) -> int:
        """Total compressed storage in bytes."""
        return self.index_bytes + self.qjl_bytes + self.norm_bytes

    @property
    def original_bytes(self) -> int:
        """Original float32 storage in bytes."""
        return self.n_vectors * self.dim * 4

    @property
    def compression_ratio(self) -> float:
        if self.compressed_bytes == 0:
            return float("inf")
        return self.original_bytes / self.compressed_bytes

    @property
    def savings_pct(self) -> float:
        if self.original_bytes == 0:
            return 0.0
        return (1 - self.compressed_bytes / self.original_bytes) * 100

    # --- serialization -------------------------------------------------------

    def save(self, path: str | pathlib.Path) -> None:
        """Save compressed vectors to a .npz file."""
        np.savez_compressed(
            path,
            packed_indices=self.packed_indices,
            norms=self.norms,
            residual_norms=self.residual_norms,
            packed_qjl_signs=self.packed_qjl_signs,
            codebook=self.codebook,
            meta=np.array([
                self.dim, self.bits, self.n_vectors, self.qjl_dim,
                self.rotation_seed, self.qjl_seed,
            ], dtype=np.int64),
        )

    @classmethod
    def load(cls, path: str | pathlib.Path) -> CompressedVectors:
        """Load compressed vectors from a .npz file."""
        data = np.load(path)
        meta = data["meta"]
        return cls(
            packed_indices=data["packed_indices"],
            norms=data["norms"],
            residual_norms=data["residual_norms"],
            packed_qjl_signs=data["packed_qjl_signs"],
            codebook=data["codebook"],
            dim=int(meta[0]),
            bits=int(meta[1]),
            n_vectors=int(meta[2]),
            qjl_dim=int(meta[3]),
            rotation_seed=int(meta[4]),
            qjl_seed=int(meta[5]),
        )
