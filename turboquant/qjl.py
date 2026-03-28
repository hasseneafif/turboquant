"""Quantized Johnson-Lindenstrauss (QJL) 1-bit residual correction.

Stage 2 of TurboQuant: after PolarQuant quantization, the residual
(rotated_vector - reconstructed) is projected through a random Gaussian
matrix and only the *sign bits* are kept.  At search time these sign
bits provide an unbiased correction to the inner product estimate.

The unbiased estimator for <r, q> using 1-bit sketches of r is:

    <r, q>_hat = ||r|| * sqrt(pi/2) * (1/m) * sum_j sign(g_j^T r) * (g_j^T q)

where g_j ~ N(0, I_d) are the rows of the projection matrix G, and m
is the number of projections (= qjl_dim).

Proof of unbiasedness:
    E[sign(g^T r) * (g^T q)] = sqrt(2/pi) * <r, q> / ||r||
    => E[ ||r|| * sqrt(pi/2) * (1/m) * sum_j ... ] = <r, q>  ✓
"""

from __future__ import annotations

import numpy as np


def generate_qjl_matrix(
    dim: int,
    projection_dim: int,
    seed: int,
) -> np.ndarray:
    """Generate the random Gaussian projection matrix for QJL.

    Rows are i.i.d. N(0, I_d) — NO scaling by 1/sqrt(m).  The
    scaling is applied in the correction formula instead to keep
    the estimator unbiased.

    Parameters
    ----------
    dim : int
        Input dimensionality.
    projection_dim : int
        Number of random projections (rows of G).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Shape ``(projection_dim, dim)``, float32.
    """
    rng = np.random.default_rng(seed)
    return rng.standard_normal((projection_dim, dim)).astype(np.float32)


def compute_qjl_signs(
    residuals: np.ndarray,
    qjl_matrix: np.ndarray,
) -> np.ndarray:
    """Compute QJL 1-bit sign sketches of the residual vectors.

    Parameters
    ----------
    residuals : np.ndarray
        Shape ``(n, dim)``, float32.
    qjl_matrix : np.ndarray
        Shape ``(projection_dim, dim)``, float32.  Rows ~ N(0, I_d).

    Returns
    -------
    np.ndarray
        Shape ``(n, projection_dim)``, int8 values in {-1, +1}.
    """
    projected = residuals @ qjl_matrix.T  # (n, projection_dim)
    signs = np.sign(projected).astype(np.int8)
    signs[signs == 0] = 1
    return signs


def qjl_correction_scores(
    query_rotated: np.ndarray,
    packed_signs: np.ndarray,
    qjl_matrix: np.ndarray,
    residual_norms: np.ndarray,
    n_vectors: int,
    qjl_dim: int,
) -> np.ndarray:
    """Compute the QJL inner-product correction for all database vectors.

    Returns an unbiased estimate of <r_i, q_rot> for each vector i:

        correction_i = residual_norm_i * sqrt(pi/2) / m * signs_i @ (G @ q_rot)

    Parameters
    ----------
    query_rotated : np.ndarray
        Rotated unit query, shape ``(dim,)``.
    packed_signs : np.ndarray
        Bit-packed QJL sign array.
    qjl_matrix : np.ndarray
        Shape ``(qjl_dim, dim)``, float32.  Rows ~ N(0, I_d).
    residual_norms : np.ndarray
        Shape ``(n_vectors,)``, float32.  L2 norms of residual vectors.
    n_vectors : int
        Number of database vectors.
    qjl_dim : int
        QJL projection dimension.

    Returns
    -------
    np.ndarray
        Shape ``(n_vectors,)`` — unbiased estimate of <residual_i, query_rotated>.
    """
    from turboquant.packing import unpack_signs

    # Project query through G (unscaled):  (qjl_dim,)
    q_proj = qjl_matrix @ query_rotated

    # Unpack all sign bits:  (n_vectors, qjl_dim) as int8
    all_signs = unpack_signs(packed_signs, n_vectors * qjl_dim)
    all_signs = all_signs.reshape(n_vectors, qjl_dim)

    # Raw dot product: signs_i @ q_proj
    raw = all_signs.astype(np.float32) @ q_proj  # (n_vectors,)

    # Apply unbiasing scale:  ||r_i|| * sqrt(pi/2) / m
    scale = residual_norms * np.float32(np.sqrt(np.pi / 2.0)) / np.float32(qjl_dim)

    return scale * raw
