"""Random orthogonal rotation matrix generation (Haar-distributed).

Uses QR decomposition of a Gaussian random matrix (Stewart 1980) to
produce a uniformly-random orthogonal matrix.  This is the rotation
step of PolarQuant — after rotation, each coordinate of a unit vector
follows a Beta(d/2 - 1/2, d/2 - 1/2) distribution, enabling
data-oblivious scalar quantization.
"""

from __future__ import annotations

import numpy as np


def generate_rotation(dim: int, seed: int) -> np.ndarray:
    """Generate a Haar-random orthogonal matrix of shape (dim, dim).

    The matrix is generated in float64 for numerical stability and
    returned as float32.  Sign ambiguity from QR is resolved by
    forcing the diagonal of R to be positive.

    Parameters
    ----------
    dim : int
        Dimensionality (e.g. 1536 for text-embedding-3-small).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Orthogonal matrix, shape ``(dim, dim)``, dtype float32.
    """
    rng = np.random.default_rng(seed)
    # Gaussian random matrix in float64
    G = rng.standard_normal((dim, dim))
    Q, R = np.linalg.qr(G)
    # Remove sign ambiguity: make diag(R) positive
    signs = np.sign(np.diag(R))
    signs[signs == 0] = 1.0
    Q = Q * signs[np.newaxis, :]
    return Q.astype(np.float32)


def rotate(vectors: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Apply rotation to a batch of vectors.

    Parameters
    ----------
    vectors : np.ndarray
        Shape ``(n, dim)``, float32.
    rotation : np.ndarray
        Orthogonal matrix, shape ``(dim, dim)``.

    Returns
    -------
    np.ndarray
        Rotated vectors, shape ``(n, dim)``, float32.
    """
    return (vectors @ rotation.T).astype(np.float32)
