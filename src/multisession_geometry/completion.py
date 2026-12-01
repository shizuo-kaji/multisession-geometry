"""Assemble overlapping local kernels and fit a global positive semidefinite Gram."""

import warnings
from collections.abc import Sequence
from numbers import Integral

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components


def _observed_matrix(data: ArrayLike) -> NDArray[np.float64]:
    raw = np.asarray(data)
    if raw.ndim != 2 or not raw.shape[0] or raw.shape[0] != raw.shape[1]:
        raise ValueError("A kernel block must be a nonempty square matrix.")
    if np.iscomplexobj(raw):
        raise ValueError("Kernel values must be real.")
    matrix = np.asarray(raw, dtype=np.float64)
    if np.isinf(matrix).any():
        raise ValueError("Use NaN for missing entries, and finite values elsewhere.")
    if not np.allclose(matrix, matrix.T, rtol=1e-8, atol=0.0, equal_nan=True):
        raise ValueError("Kernel values and their observation mask must be symmetric.")
    # Exactly symmetric data and gradients even when input differs by roundoff.
    return 0.5 * matrix + 0.5 * matrix.T


def _indexed_blocks(blocks: Sequence[ArrayLike], indices: Sequence[ArrayLike]):
    if len(blocks) == 0 or len(blocks) != len(indices):
        raise ValueError("Supply one index vector for each kernel block.")
    id_vectors = [np.asarray(ids) for ids in indices]
    for ids in id_vectors:
        if ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu":
            raise ValueError("Each index vector must contain integer IDs.")
        if np.unique(ids).size != ids.size:
            raise ValueError("IDs within a block must be distinct.")
    all_ids = np.unique(np.concatenate(id_vectors))
    n = all_ids.size
    if not np.array_equal(all_ids, np.arange(n)):
        raise ValueError("Global IDs must be consecutive integers starting at 0.")
    matrices = [_observed_matrix(block) for block in blocks]
    if any(matrix.shape[0] != ids.size for matrix, ids in zip(matrices, id_vectors)):
        raise ValueError("Each block needs an ID for every row and column.")
    return matrices, [ids.astype(np.intp, copy=False) for ids in id_vectors], n


def _merge_blocks(matrices, id_vectors, n):
    means = np.zeros((n, n))
    counts = np.zeros((n, n), dtype=np.intp)
    for local, ids in zip(matrices, id_vectors):
        ix = np.ix_(ids, ids)
        present = np.isfinite(local)
        counts[ix] += present
        # An incremental weighted average avoids overflowing the sum of large
        # repeated observations. The count can be zero only for missing pairs.
        weight = present / np.maximum(counts[ix], 1)
        means[ix] = (1.0 - weight) * means[ix] + weight * np.where(present, local, 0)
    means[counts == 0] = np.nan
    return means


def merge_observations(
    blocks: Sequence[ArrayLike], indices: Sequence[ArrayLike]
) -> NDArray[np.float64]:
    """Build an (n, n) kernel in global ID order from local square blocks.

    indices[i][j] gives the global integer ID of local row and column j.
    Use distinct IDs per block and consecutive IDs 0 through n-1 overall.
    NaN is allowed for symmetrically missing pairs within a block. Each
    finite observation contributes equally to its pair's arithmetic mean.
    Pairs missing everywhere remain NaN.
    """
    return _merge_blocks(*_indexed_blocks(blocks, indices))


def _initial_factor(target, mask, rank):
    # Start from a fully observed group, favoring items measured together
    # with many others. Its Gram provides one local coordinate system.
    group = []
    candidates = np.flatnonzero(np.diag(mask))
    degree = mask.sum(axis=1)
    while candidates.size:
        pivot = candidates[np.argmax(degree[candidates])]
        group.append(pivot)
        candidates = candidates[(candidates != pivot) & mask[pivot, candidates]]
    if len(group) >= rank:
        values, vectors = np.linalg.eigh(target[np.ix_(group, group)])
        if values[-rank] > len(group) * np.finfo(float).eps * np.max(np.abs(values)):
            factor = np.zeros((len(mask), rank))
            factor[group] = vectors[:, -rank:] * np.sqrt(values[-rank:])
            placed = np.zeros(len(mask), dtype=bool)
            placed[group] = True
            # Each row's observed dot products give a linear system in its
            # coordinates. This also propagates through chains of sessions.
            while not placed.all():
                count = placed.sum()
                for row in np.flatnonzero(~placed):
                    neighbors = mask[row] & placed
                    if neighbors.sum() >= rank:
                        point, _, local_rank, _ = np.linalg.lstsq(
                            factor[neighbors], target[row, neighbors], rcond=None
                        )
                        if local_rank == rank:
                            factor[row] = point
                            placed[row] = True
                if placed.sum() == count:
                    break
            if placed.all():
                return factor

    # Irregular masks may contain no such group or insufficient overlap.
    values, vectors = np.linalg.eigh(target)
    return vectors[:, -rank:] * np.sqrt(np.maximum(values[-rank:], 1e-6))


def complete_kernel(
    observed: ArrayLike, *, rank: int, initial: ArrayLike | None = None, max_iter: int = 500
) -> NDArray[np.float64]:
    """Fit a rank-at-most-r PSD Gram matrix to observed entries using L-BFGS.

    observed is a dense symmetric matrix with NaN for missing entries. On
    its finite entries we minimize the squared error of Z @ Z.T, including
    observed diagonals. Supply an optional full-column-rank factor initial
    of shape (n, rank). The default initializes coordinates from a fully
    observed group and extends through overlaps spanning the requested rank.
    If the mask prevents extension it uses a zero-filled spectral start.
    Connected observations are required. An incomplete graph may admit many
    completions, and the nonconvex fit can depend on the starting factor.
    """
    matrix = _observed_matrix(observed)
    n = matrix.shape[0]
    if isinstance(rank, bool) or not isinstance(rank, Integral) or not 1 <= rank <= n:
        raise ValueError("rank must be an integer between 1 and the number of items.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, Integral) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    mask = np.isfinite(matrix)
    if not mask.any() or connected_components(mask, directed=False, return_labels=False) != 1:
        raise ValueError("The observed pairs must connect all items.")
    scale = np.max(np.abs(matrix[mask]))
    if initial is not None:
        factor = np.asarray(initial)
        if np.iscomplexobj(factor) or factor.shape != (n, rank):
            raise ValueError("initial must be a real factor with shape (n, rank).")
        factor = np.asarray(factor, dtype=np.float64)
        if not np.isfinite(factor).all() or np.linalg.matrix_rank(factor) != rank:
            raise ValueError("initial must be finite with full column rank.")
    if scale == 0:
        return np.zeros_like(matrix)
    target = np.where(mask, matrix, 0.0) / scale
    if initial is None:
        factor = _initial_factor(target, mask, rank)
        empty = (np.linalg.norm(factor, axis=1) < 1e-10) & (np.diag(target) > 0)
        if empty.any():
            # A zero row is stationary when all its observed cross-terms are
            # zero. Give it the known norm and a reproducible orientation.
            directions = np.random.default_rng(0).standard_normal((empty.sum(), rank))
            factor[empty] = directions * (
                np.sqrt(np.diag(target)[empty]) / np.linalg.norm(directions, axis=1)
            )[:, None]
    else:
        factor = factor / np.sqrt(scale)

    def objective(flat: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        z = flat.reshape(n, rank)
        error = np.where(mask, z @ z.T - target, 0.0)
        return 0.5 * np.sum(error**2), (2.0 * (error @ z)).ravel()

    fit = minimize(
        objective,
        factor.ravel(),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_iter, "ftol": 1e-13, "gtol": 1e-9},
    )
    if not fit.success:
        warnings.warn(
            f"Kernel completion stopped early: {fit.message}", RuntimeWarning, stacklevel=2
        )
    z = fit.x.reshape(n, rank) * np.sqrt(scale)
    return z @ z.T
