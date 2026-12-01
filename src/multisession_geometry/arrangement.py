"""Correlation distances between a reference pattern and repeated variants."""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .kernels import _unit_rows


class ArrangementDistances(NamedTuple):
    """Mean reference-to-repeat distance, mean between-repeat distance, and NAI."""

    reference_distance: NDArray[np.float64]
    repeat_distance: NDArray[np.float64]
    index: NDArray[np.float64]


def _profiles(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if data.dtype.kind not in "biuf":
        raise ValueError("Response profiles must contain real numbers.")
    data = np.asarray(data, dtype=np.float64)
    if np.isinf(data).any():
        raise ValueError("Use NaN for missing features; infinite responses are invalid.")
    valid = ~np.isnan(data).any(axis=-1) & (data != data[..., :1]).any(axis=-1)
    unit = np.zeros_like(data)
    unit[valid] = _unit_rows(data[valid], center=True)
    return unit, valid


def arrangement_distances(reference: ArrayLike, repeats: ArrayLike) -> ArrangementDistances:
    """Compare one reference profile with repeated variants using 1 - Pearson r.

    Supply reference with shape (..., features) and repeats with shape
    (..., variants, features). Leading dimensions broadcast. For example, use
    (items, 1, features) with (items, conditions, variants, features).

    reference_distance averages over valid variants; repeat_distance averages
    over their distinct unordered pairs. The natural arrangement index (NAI)
    is (reference_distance - repeat_distance) / (reference_distance + repeat_distance).

    A constant profile or one containing any NaN has undefined correlation and
    is omitted as a whole. A missing reference invalidates reference_distance.
    An empty set of valid pairs gives NaN for its respective mean. The index
    is NaN if either distance is undefined or their sum is numerically zero
    (at most 32 times squared float64 machine epsilon).
    """
    reference = np.asarray(reference)
    repeats = np.asarray(repeats)
    if reference.ndim < 1 or repeats.ndim < 2:
        raise ValueError("Expected a reference feature axis and repeat and feature axes.")
    if reference.shape[-1] < 2 or reference.shape[-1] != repeats.shape[-1]:
        raise ValueError("Profiles need the same feature dimension, with at least two features.")
    shape = np.broadcast_shapes(reference.shape[:-1], repeats.shape[:-2])
    ref, valid_ref = _profiles(reference)
    variants, valid = _profiles(repeats)
    d_ref = np.full(shape, np.nan)
    d_repeat = np.full(shape, np.nan)
    index = np.full(shape, np.nan)
    if repeats.shape[-2] == 0:
        return ArrangementDistances(d_ref, d_repeat, index)

    # For centered unit vectors, 1 - r = ||u - v||^2 / 2.
    count = valid.sum(axis=-1)
    squared = ((ref[..., None, :] - variants) ** 2).sum(axis=-1)
    total = 0.5 * np.sum(squared, axis=-1, where=valid)
    np.divide(total, count, out=d_ref, where=valid_ref & (count > 0))

    # The sum of squared pairwise distances equals count times the scatter
    # about the centroid. Work around a valid variant so identical repeats
    # give an exact zero, even when many copies are averaged.
    first = np.argmax(valid, axis=-1)[..., None, None]
    shifted = variants - np.take_along_axis(variants, first, axis=-2)
    centroid = shifted.sum(axis=-2, where=valid[..., None]) / np.maximum(count, 1)[..., None]
    scatter = ((shifted - centroid[..., None, :]) ** 2).sum(axis=-1)
    np.divide(scatter.sum(axis=-1, where=valid), count - 1, out=d_repeat, where=count > 1)

    np.clip(d_ref, 0, 2, out=d_ref)
    np.clip(d_repeat, 0, 2, out=d_repeat)
    denominator = d_ref + d_repeat
    zero_tolerance = 32 * np.finfo(float).eps**2
    np.divide(d_ref - d_repeat, denominator, out=index, where=denominator > zero_tolerance)
    return ArrangementDistances(d_ref, d_repeat, index)
