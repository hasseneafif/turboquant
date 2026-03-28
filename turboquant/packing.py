"""Bit-packing utilities for quantization indices and QJL sign bits."""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Index packing  (arbitrary bit-width: 1-8 bits per value)
# ---------------------------------------------------------------------------

def pack_indices(indices: np.ndarray, bits: int) -> np.ndarray:
    """Pack an array of integer indices into a uint8 byte array.

    Parameters
    ----------
    indices : np.ndarray
        Flat uint8/uint16 array with values in [0, 2^bits).
    bits : int
        Bits per index (1-8).

    Returns
    -------
    np.ndarray
        uint8 byte array with tightly packed indices.
    """
    if bits < 1 or bits > 8:
        raise ValueError(f"bits must be 1-8, got {bits}")

    flat = indices.ravel().astype(np.uint16)
    n = flat.shape[0]
    total_bits = n * bits
    n_bytes = (total_bits + 7) // 8
    packed = np.zeros(n_bytes, dtype=np.uint8)

    # Vectorised approach: build a bit-stream then repack into bytes.
    # For each value we scatter its `bits` bits into the output bytes.
    bit_offset = np.arange(n, dtype=np.uint64) * bits
    for b in range(bits):
        # bit b of each value
        bit_vals = ((flat >> b) & 1).astype(np.uint8)
        positions = bit_offset + b
        byte_idx = (positions >> 3).astype(np.intp)
        bit_idx = (positions & 7).astype(np.uint8)
        np.add.at(packed, byte_idx, bit_vals << bit_idx)

    return packed


def unpack_indices(packed: np.ndarray, bits: int, count: int) -> np.ndarray:
    """Unpack a byte array back to integer indices.

    Parameters
    ----------
    packed : np.ndarray
        uint8 byte array produced by :func:`pack_indices`.
    bits : int
        Bits per index (must match the value used for packing).
    count : int
        Total number of indices to unpack.

    Returns
    -------
    np.ndarray
        uint8 array of length *count* with unpacked values.
    """
    if bits < 1 or bits > 8:
        raise ValueError(f"bits must be 1-8, got {bits}")

    out = np.zeros(count, dtype=np.uint8)
    bit_offset = np.arange(count, dtype=np.uint64) * bits

    for b in range(bits):
        positions = bit_offset + b
        byte_idx = (positions >> 3).astype(np.intp)
        bit_idx = (positions & 7).astype(np.uint8)
        bit_vals = (packed[byte_idx] >> bit_idx) & 1
        out |= (bit_vals << b).astype(np.uint8)

    return out


# ---------------------------------------------------------------------------
# Sign-bit packing  (+1 / -1  <-->  packed bits)
# ---------------------------------------------------------------------------

def pack_signs(signs: np.ndarray) -> np.ndarray:
    """Pack a +1/-1 array into a uint8 bit array.

    +1 is stored as bit 1, -1 (or 0) as bit 0.
    """
    flat = signs.ravel()
    bits = (flat > 0).astype(np.uint8)
    return np.packbits(bits, bitorder="little")


def unpack_signs(packed: np.ndarray, count: int) -> np.ndarray:
    """Unpack a bit array back to +1/-1 values (int8)."""
    bits = np.unpackbits(packed, bitorder="little")[:count]
    # 0 -> -1, 1 -> +1
    return (bits.astype(np.int8) * 2 - 1)
