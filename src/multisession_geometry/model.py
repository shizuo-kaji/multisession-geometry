"""Linear alignment of multiple feature spaces using matched observations."""

from __future__ import annotations

from collections.abc import Sequence
from numbers import Integral, Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _matrix(data: ArrayLike) -> NDArray[np.float64]:
    array = np.asarray(data)
    if array.ndim != 2 or array.shape[1] == 0:
        raise ValueError("A view must be a matrix with at least one feature.")
    if array.dtype.kind not in "biuf":
        raise ValueError("View features must be real-valued numbers.")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("View features must be finite.")
    return array


class GCCA:
    """Align views with ridge-regularized MAXVAR generalized CCA.

    Each training matrix has shape (n_matched, n_features_i). Row j must
    identify the same observation in every view. Feature counts can differ.
    The estimator centers each column using the corresponding training view.

    n_components is the number of shared coordinates and must not exceed the
    numerical rank of any centered view. The nonnegative, dimensionless ridge
    multiplies the mean squared retained singular value in each view. Scaling
    all features of a view together therefore preserves its influence.

    After fitting, consensus_ contains centered shared scores with unit sample
    covariance. eigenvalues_ contains the corresponding eigenvalues of the sum
    of the views' ridge projection matrices, in decreasing order. Each is at
    most the number of views. weights_ maps each centered view to its fitted
    approximation of the consensus. Tied eigenvalues identify a subspace
    whose individual axes can rotate.
    """

    def __init__(self, n_components: int = 2, *, ridge: float = 1e-3):
        if isinstance(n_components, bool) or not isinstance(n_components, Integral):
            raise ValueError("n_components must be a positive integer.")
        if n_components < 1:
            raise ValueError("n_components must be a positive integer.")
        if isinstance(ridge, bool) or not isinstance(ridge, Real):
            raise ValueError("ridge must be a finite, nonnegative number.")
        if not np.isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be a finite, nonnegative number.")
        self.n_components = int(n_components)
        self.ridge = float(ridge)

    def fit(self, views: Sequence[ArrayLike]) -> GCCA:
        """Fit all view maps on identically ordered, matched training rows."""
        if len(views) < 2:
            raise ValueError("GCCA requires at least two views.")
        centers, factors, decoders = [], [], []
        n_matched = None
        for i, data in enumerate(views):
            original = np.asarray(data)
            matrix = _matrix(original)
            if n_matched is None:
                n_matched = matrix.shape[0]
                if n_matched < 2:
                    raise ValueError("GCCA requires at least two matched rows.")
            elif matrix.shape[0] != n_matched:
                raise ValueError("All training views must contain the same matched rows.")

            # Keep the mean in two parts so small variations around a large
            # baseline survive at prediction time as well as during training.
            origin = matrix[0].copy()
            shifted = matrix - origin
            offset = shifted.mean(axis=0)
            left, singular, right_t = np.linalg.svd(shifted - offset, full_matrices=False)
            precision = np.finfo(float).eps
            if original.dtype.kind == "f":
                precision = max(precision, np.finfo(original.dtype).eps)
            tolerance = precision * max(matrix.shape) * singular[0]
            rank = np.count_nonzero(singular > tolerance)
            if self.n_components > rank:
                raise ValueError(
                    f"View {i} has centered rank {rank}; "
                    f"n_components={self.n_components} exceeds this rank."
                )
            singular = singular[:rank]
            relative = singular / singular[0]
            penalty = np.sqrt(self.ridge) * np.sqrt(np.mean(relative**2))
            shrinkage = relative / np.hypot(relative, penalty)

            # H_i = F_i F_i.T is the ridge projection in observation space.
            # Its factorization avoids constructing the dense H_i matrix.
            factors.append(left[:, :rank] * shrinkage)
            decoders.append(right_t[:rank].T * (shrinkage / singular))
            centers.append((origin, offset))

        # Left singular vectors of [F_1 ... F_v] diagonalize sum_i H_i.
        joint = np.concatenate(factors, axis=1)
        basis, spectrum, _ = np.linalg.svd(joint, full_matrices=False)
        consensus = basis[:, : self.n_components] * np.sqrt(n_matched - 1)
        pivots = np.argmax(np.abs(consensus), axis=0)
        consensus *= np.sign(consensus[pivots, np.arange(self.n_components)])
        weights = tuple(
            decoder @ (factor.T @ consensus)
            for decoder, factor in zip(decoders, factors)
        )

        self._centers = tuple(centers)
        self.weights_ = weights
        self.consensus_ = consensus
        self.eigenvalues_ = spectrum[: self.n_components] ** 2
        return self

    def transform(self, X: ArrayLike, *, view: int) -> NDArray[np.float64]:
        """Project rows from one view using that view's training mean and map."""
        if not hasattr(self, "weights_"):
            raise RuntimeError("Call fit before transform.")
        if isinstance(view, bool) or not isinstance(view, Integral):
            raise ValueError("view must be an integer index of a fitted view.")
        if not 0 <= view < len(self.weights_):
            raise ValueError(f"view must be between 0 and {len(self.weights_) - 1}.")
        matrix = _matrix(X)
        origin, offset = self._centers[view]
        if matrix.shape[1] != origin.size:
            raise ValueError(f"Expected {origin.size} features for view {view}.")
        return ((matrix - origin) - offset) @ self.weights_[view]

    def fit_transform(self, views: Sequence[ArrayLike]) -> tuple[NDArray[np.float64], ...]:
        """Fit the model and return each view's projected training rows."""
        self.fit(views)
        return tuple(self.transform(data, view=i) for i, data in enumerate(views))
