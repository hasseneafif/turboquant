"""Lloyd-Max optimal scalar quantizer for the Beta distribution.

After rotating a unit-norm vector by a Haar-random orthogonal matrix,
each coordinate follows a symmetric distribution on [-1, 1] with PDF
proportional to (1 - t^2)^{(d-3)/2}.  This is equivalent to a scaled-
and-shifted Beta(alpha, alpha) with alpha = (d-1)/2.

We compute Lloyd-Max centroids for this distribution, giving the MSE-
optimal scalar quantizer that PolarQuant uses in its first stage.
"""

from __future__ import annotations

import functools
from typing import Tuple

import numpy as np
from scipy import integrate, stats


# ---------------------------------------------------------------------------
# Distribution helpers
# ---------------------------------------------------------------------------

def _make_beta_dist(dim: int) -> stats.rv_continuous:
    """Return the scipy Beta distribution for the rotated coordinate.

    On the standard [0, 1] interval the parameter is
    alpha = beta_param = (d - 1) / 2.  We shift to [-1, 1] via
    loc=-1, scale=2.
    """
    alpha = (dim - 1) / 2.0
    return stats.beta(alpha, alpha, loc=-1.0, scale=2.0)


def _conditional_expectation(
    dist: stats.rv_continuous, lo: float, hi: float,
) -> float:
    """E[X | lo < X < hi] for the given distribution."""
    prob = dist.cdf(hi) - dist.cdf(lo)
    if prob < 1e-15:
        return (lo + hi) / 2.0
    moment, _ = integrate.quad(lambda x: x * dist.pdf(x), lo, hi)
    return moment / prob


# ---------------------------------------------------------------------------
# Lloyd-Max iteration
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=64)
def lloyd_max_beta(
    dim: int,
    bits: int,
    max_iter: int = 200,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Lloyd-Max centroids and boundaries for the rotated-coordinate
    distribution at *dim* dimensions and *bits* bits.

    Parameters
    ----------
    dim : int
        Vector dimensionality (e.g. 1536).
    bits : int
        Number of quantization bits (this is the PolarQuant bits, i.e.
        total_bits - 1).  Produces ``2**bits`` centroids.
    max_iter : int
        Maximum Lloyd-Max iterations.
    tol : float
        Convergence tolerance on centroid movement.

    Returns
    -------
    centroids : np.ndarray
        float64, shape ``(2**bits,)`` — sorted centroid values.
    boundaries : np.ndarray
        float64, shape ``(2**bits - 1,)`` — decision boundaries between
        adjacent centroids (used with ``np.searchsorted``).
    """
    n_levels = 1 << bits
    dist = _make_beta_dist(dim)

    # Support of the shifted Beta: [-1, 1]
    lo, hi = -1.0, 1.0

    # Initialise boundaries uniformly
    boundaries = np.linspace(lo, hi, n_levels + 1)[1:-1]  # inner boundaries
    centroids = np.zeros(n_levels, dtype=np.float64)

    for _ in range(max_iter):
        # --- centroid update (conditional expectations) ---
        edges = np.concatenate([[lo], boundaries, [hi]])
        for i in range(n_levels):
            centroids[i] = _conditional_expectation(dist, edges[i], edges[i + 1])

        # --- boundary update (midpoints of adjacent centroids) ---
        new_boundaries = (centroids[:-1] + centroids[1:]) / 2.0

        if np.max(np.abs(new_boundaries - boundaries)) < tol:
            break
        boundaries = new_boundaries

    return centroids.astype(np.float64), boundaries.astype(np.float64)


def quantize(values: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    """Quantize values to nearest centroid using decision boundaries.

    Parameters
    ----------
    values : np.ndarray
        Array of float values to quantize.
    boundaries : np.ndarray
        Sorted decision boundaries from :func:`lloyd_max_beta`.

    Returns
    -------
    np.ndarray
        uint8 array of centroid indices.
    """
    return np.searchsorted(boundaries, values).astype(np.uint8)
