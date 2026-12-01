"""Pairwise kernels and low-rank reconstruction from shared landmarks."""

from collections.abc import Iterable
from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _real_matrix(value: ArrayLike, name: str) -> NDArray[np.float64]:
    matrix = np.asarray(value)
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError(f"{name} must be a nonempty two-dimensional array")
    if matrix.dtype.kind not in "biuf":
        raise ValueError(f"{name} must contain real numbers")
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"{name} contains nonfinite values")
    return matrix


def _unit_rows(x: NDArray[np.float64], center: bool) -> NDArray[np.float64]:
    # Power-of-two scaling preserves close values while keeping norms in range.
    _, exponents = np.frexp(np.max(np.abs(x), axis=1, keepdims=True))
    scaled = np.ldexp(x, -exponents)
    if center:
        scaled -= scaled[:, :1].copy()
        scaled -= scaled.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(scaled, axis=1, keepdims=True)
    if np.any(norms == 0):
        message = "correlation needs nonconstant rows" if center else "cosine needs nonzero rows"
        raise ValueError(message)
    return scaled / norms


def pairwise_kernel(
    X: ArrayLike,
    Y: ArrayLike | None = None,
    *,
    metric: str = "linear",
    sigma: float = 1.0,
) -> NDArray[np.float64]:
    """Compute similarities between rows of two samples-by-features arrays.

    With Y omitted, return the Gram matrix of X. Supported metrics are
    'linear' (dot product), 'cosine', 'correlation' (Pearson correlation across
    features), and 'rbf' (Gaussian with positive bandwidth sigma). Cosine
    requires nonzero rows and correlation requires nonconstant rows.
    """
    x = _real_matrix(X, "X")
    y = x if Y is None else _real_matrix(Y, "Y")
    if x.shape[1] != y.shape[1]:
        raise ValueError("X and Y must have the same feature dimension")
    if metric == "linear":
        with np.errstate(over="ignore", invalid="ignore"):
            gram = x @ y.T
        if not np.isfinite(gram).all():
            raise ValueError("linear kernel exceeds float64 range; rescale the features")
        return gram
    if metric in ("cosine", "correlation"):
        normalized_x = _unit_rows(x, center=metric == "correlation")
        normalized_y = normalized_x if y is x else _unit_rows(y, center=metric == "correlation")
        return normalized_x @ normalized_y.T
    if metric != "rbf":
        raise ValueError("metric must be 'linear', 'cosine', 'correlation', or 'rbf'")
    if isinstance(sigma, bool) or not isinstance(sigma, Real):
        raise ValueError("sigma must be a finite positive number")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be a finite positive number")
    # Direct differences stay accurate for nearby points with a large common
    # offset. Only a single row of pairwise differences is live at a time.
    if sigma >= 1.0:
        x, y, sigma = x * 0.5, y * 0.5, sigma * 0.5
    gram = np.empty((len(x), len(y)))
    with np.errstate(over="ignore", under="ignore"):
        for i, row in enumerate(x):
            difference = (row - y) / sigma
            gram[i] = np.exp(-0.5 * np.einsum("ij,ij->i", difference, difference))
    return gram


def nystrom_features(
    landmark_columns: Iterable[ArrayLike],
    *,
    rtol: float | None = None,
) -> NDArray[np.float64]:
    """Return a factor Z such that Z @ Z.T is a joint Nyström Gram estimate.

    For m aligned landmarks pass one (m + u, m) array per session. Its first
    m rows are the landmark Gram matrix in the same order in every session.
    The next u rows compare that session's unique samples to the landmarks.
    All sessions must use compatible kernel scales.

    Average the landmark Gram matrices, then keep eigenvalues strictly above
    rtol times the largest eigenvalue. The default rtol is m times the largest
    machine epsilon of the inputs and float64. Columns are ordered by decreasing
    eigenvalue. Rows contain the m landmarks once followed by the unique samples
    of each session in input order. All-zero landmarks give a zero-column factor.

    This estimates within-session as well as between-session similarities using
    only the landmark columns. Directions outside the landmark span cannot be
    recovered.
    """
    if rtol is not None:
        if isinstance(rtol, bool) or not isinstance(rtol, Real):
            raise ValueError("rtol must be in [0, 1)")
        if not 0 <= rtol < 1:
            raise ValueError("rtol must be in [0, 1)")
    inputs = [np.asarray(block) for block in landmark_columns]
    if not inputs:
        raise ValueError("provide at least one session's landmark columns")
    blocks = [_real_matrix(block, "landmark columns") for block in inputs]
    m = blocks[0].shape[1]
    # Eigensolver arithmetic stays in range even when a valid Gram matrix
    # has entries near the limits of float64.
    anchor_scale = max(np.max(np.abs(block[:m])) for block in blocks) or 1.0
    pooled = np.zeros((m, m))
    precision = np.finfo(np.float64).eps
    for i, (original, block) in enumerate(zip(inputs, blocks)):
        if block.shape[1] != m or block.shape[0] < m:
            raise ValueError(f"session {i} needs m aligned landmark rows and m columns")
        eps = np.finfo(np.float64).eps
        if original.dtype.kind == "f":
            eps = max(eps, np.finfo(original.dtype).eps)
        precision = max(precision, eps)
        anchor = block[:m] / anchor_scale
        tolerance = m * eps * np.max(np.abs(anchor))
        if np.max(np.abs(anchor - anchor.T)) > tolerance:
            raise ValueError(f"landmark Gram matrix in session {i} must be symmetric")
        pooled += anchor / len(blocks)
    pooled = 0.5 * pooled + 0.5 * pooled.T
    eigenvalues, vectors = np.linalg.eigh(pooled)
    if eigenvalues[0] < -m * precision * np.max(np.abs(eigenvalues)):
        raise ValueError("mean landmark Gram matrix must be positive semidefinite")
    threshold = (m * precision if rtol is None else rtol) * eigenvalues[-1]
    keep = np.flatnonzero(eigenvalues > threshold)[::-1]
    basis = vectors[:, keep]
    scales = np.sqrt(eigenvalues[keep])
    root_scale = np.sqrt(anchor_scale)
    factors = [basis * (scales * root_scale)]
    for block in blocks:
        factors.append(((block[m:] / root_scale) @ basis) / scales)
    return np.vstack(factors)
