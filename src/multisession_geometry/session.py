"""Session-specific unit embeddings of overlapping similarity observations."""

import warnings
from collections.abc import Sequence
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components

from .completion import _indexed_blocks, _initial_factor, _merge_blocks
from .kernels import _unit_rows


def fit_session_embeddings(
    blocks: Sequence[ArrayLike],
    indices: Sequence[ArrayLike],
    *,
    rank: int,
    alignment: float = 1.0,
    max_iter: int = 500,
) -> tuple[NDArray[np.float64], ...]:
    """Fit unit coordinates for each measured item in each session.

    Supply at least two symmetric cosine or Pearson similarity blocks and
    their global integer row IDs, as for merge_observations. Off-diagonal
    NaN pairs are unobserved. Diagonals may be one or NaN. The union of
    observed pairs must connect the IDs.

    Over unit vectors of dimension rank (2 through the number of IDs),
    minimize the mean squared dot-product error over finite unordered local
    pairs plus alignment times the mean squared Euclidean distance over
    unordered pairs of copies of the same ID in different sessions. A pair
    measured in two sessions contributes twice to the local fit. Returning
    one factor per session preserves the supplied local row orders.

    For fitted factors a and b, use a @ b.T to predict the within- or
    between-session similarities. These coordinates represent the fitted
    items; the method does not learn a map from features to new items.
    The objective is nonconvex. Connected but low-rank overlaps may leave
    relative orientations ambiguous. At alignment=0, relative orientations
    are unconstrained by the objective.
    """
    if len(blocks) < 2:
        raise ValueError("At least two sessions are needed for alignment.")
    matrices, id_vectors, n = _indexed_blocks(blocks, indices)
    if isinstance(rank, bool) or not isinstance(rank, Integral) or not 2 <= rank <= n:
        raise ValueError("rank must be an integer between 2 and the number of items.")
    if isinstance(max_iter, bool) or not isinstance(max_iter, Integral) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer.")
    if isinstance(alignment, bool) or not isinstance(alignment, Real):
        raise ValueError("alignment must be a finite nonnegative number.")
    if not np.isfinite(alignment) or alignment < 0:
        raise ValueError("alignment must be a finite nonnegative number.")

    for matrix in matrices:
        if np.any(np.abs(matrix) > 1.0 + 1e-6):
            raise ValueError("Similarities must be in [-1, 1] up to roundoff.")
        diagonal = np.diag(matrix)
        if np.any(np.abs(diagonal - 1.0) > 1e-6):
            raise ValueError("Observed diagonal entries must equal one.")
        np.clip(matrix, -1.0, 1.0, out=matrix)
        np.fill_diagonal(matrix, 1.0)

    pooled = _merge_blocks(matrices, id_vectors, n)
    mask = np.isfinite(pooled)
    if connected_components(mask, directed=False, return_labels=False) != 1:
        raise ValueError("Observed pairs and shared IDs must connect all items.")
    pooled_factor = _initial_factor(np.where(mask, pooled, 0.0), mask, rank)
    rng = np.random.default_rng(0)
    zero_rows = ~np.any(pooled_factor, axis=1)
    pooled_factor[zero_rows] = rng.standard_normal((zero_rows.sum(), rank))
    pooled_factor = _unit_rows(pooled_factor, center=False)

    all_ids = np.concatenate(id_vectors)
    counts = np.bincount(all_ids, minlength=n)
    _, first = np.unique(all_ids, return_index=True)
    n_matches = int(np.sum(counts * (counts - 1) // 2))
    boundaries = np.cumsum([0, *(len(ids) for ids in id_vectors)])
    slices = [slice(start, stop) for start, stop in zip(boundaries[:-1], boundaries[1:])]
    # Count each unordered local pair once; use both triangles in the gradient.
    observed = [np.isfinite(matrix) & ~np.eye(len(matrix), dtype=bool) for matrix in matrices]
    n_pairs = sum(mask.sum() // 2 for mask in observed)
    # A constant rescaling of the objective keeps very large penalties finite.
    scale = max(1.0, alignment)
    fit_weight = (1.0 / scale) / n_pairs
    match_weights = ((alignment / scale) / n_matches) * counts[all_ids, None]

    def group_center(x):
        # Center about a copy first, so identical rows have exactly zero scatter.
        first_rows = x[first]
        shifted = x - first_rows[all_ids]
        means = np.zeros((n, rank))
        np.add.at(means, all_ids, shifted)
        means /= counts[:, None]
        return first_rows + means, shifted - means[all_ids]

    # The alignment Hessian in the directions separating copies grows as
    # 2 * alignment * copies / n_matches; it vanishes on shared directions.
    # A symmetric change of optimizer coordinates balances these curvatures.
    attenuation = 1.0 / np.hypot(1.0, np.sqrt(alignment) * np.sqrt(
        len(all_ids) * (counts[all_ids, None] / n_matches)
    ))

    def condition(x):
        means, deviations = group_center(x)
        return means[all_ids] + attenuation * deviations

    def loss_and_gradient(z):
        loss = 0.0
        grad = np.empty_like(z)
        for rows, target, seen in zip(slices, matrices, observed):
            local = z[rows]
            error = np.where(seen, local @ local.T - target, 0.0)
            loss += 0.5 * fit_weight * np.sum(error**2)
            grad[rows] = (2.0 * fit_weight) * (error @ local)
        _, deviation = group_center(z)
        # For k copies, sum of squared pair distances = k * centered scatter.
        loss += np.sum(match_weights * deviation**2)
        grad += 2.0 * match_weights * deviation
        return loss, grad

    initial = pooled_factor[all_ids]
    initial_loss, _ = loss_and_gradient(initial)
    if initial_loss > 1e-26:
        # Perturb only inexact starts. A lower-dimensional start can otherwise
        # trap all future gradients in its subspace, including a collinear saddle.
        initial += 1e-3 / np.sqrt(rank) * rng.standard_normal(initial.shape)
        initial /= np.linalg.norm(initial, axis=1, keepdims=True)

    def objective(flat):
        raw = condition(flat.reshape(-1, rank))
        norms = np.linalg.norm(raw, axis=1, keepdims=True)
        if np.any(norms < 1e-12):
            return np.inf, np.zeros_like(flat)
        unit = raw / norms
        loss, grad = loss_and_gradient(unit)
        tangent = grad - np.sum(grad * unit, axis=1, keepdims=True) * unit
        # Optimize normalized directions. A radial penalty selects a unit
        # representative without changing the objective over directions.
        radial = norms - 1.0
        value = len(unit) * (scale * loss) + np.sum(radial**2)
        derivative = len(unit) * (scale * tangent) / norms + 2.0 * radial * unit
        return value, condition(derivative).ravel()

    result = minimize(
        objective, initial.ravel(), method="L-BFGS-B", jac=True,
        options={"maxiter": max_iter, "ftol": 1e-14, "gtol": 1e-9},
    )
    if not result.success:
        warnings.warn(
            f"Session embedding fit stopped early: {result.message}",
            RuntimeWarning,
            stacklevel=2,
        )
    factors = condition(result.x.reshape(-1, rank))
    factors = factors / np.linalg.norm(factors, axis=1, keepdims=True)
    return tuple(factors[rows] for rows in slices)
