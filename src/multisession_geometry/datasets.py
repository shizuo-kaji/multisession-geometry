"""Synthetic sessions with shared landmarks and known latent coordinates."""

from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class SyntheticViews:
    """Matched common rows followed by session-specific observations.

    `views[i][j]` measures the point with global ID `indices[i][j]`.
    The first `n_common` IDs occur in every session in the same order.
    The rows of `latent` follow global ID order, with exclusive rows
    grouped by session. Use these noise-free coordinates for evaluation.
    """

    views: tuple[np.ndarray, ...]
    indices: tuple[np.ndarray, ...]
    latent: np.ndarray
    n_common: int


def _count(value: int, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def make_synthetic_views(
    *,
    n_common: int = 18,
    private_sizes: Sequence[int] = (12, 10, 8),
    n_latent: int = 3,
    n_features: int = 8,
    noise: float = 0.05,
    seed: int | None = 0,
) -> SyntheticViews:
    """Generate reproducible multi-session measurements from a Gaussian latent space.

    Each session observes all common points and its own exclusive points through
    an independent isometric embedding into `n_features` coordinates. Additive
    independent Gaussian noise has standard deviation `noise` per coordinate.
    At zero noise, each local Gram matrix equals its corresponding latent block.
    All random draws use a local generator. Set `seed=None` for fresh draws.
    """
    n_common = _count(n_common, "n_common", 1)
    n_latent = _count(n_latent, "n_latent", 1)
    n_features = _count(n_features, "n_features", n_latent)
    sizes = tuple(_count(size, "private_sizes entry", 0) for size in private_sizes)
    if len(sizes) < 2:
        raise ValueError("private_sizes must specify at least two sessions")
    if isinstance(noise, bool) or not isinstance(noise, Real) or not np.isfinite(noise) or noise < 0:
        raise ValueError("noise must be finite and nonnegative")

    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((n_common + sum(sizes), n_latent))
    common_ids = np.arange(n_common)
    offset = n_common
    views = []
    indices = []
    for size in sizes:
        ids = np.concatenate((common_ids, np.arange(offset, offset + size)))
        basis, _ = np.linalg.qr(rng.standard_normal((n_features, n_latent)))
        observed = latent[ids] @ basis.T
        observed += noise * rng.standard_normal(observed.shape)
        views.append(observed)
        indices.append(ids)
        offset += size
    return SyntheticViews(tuple(views), tuple(indices), latent, n_common)
