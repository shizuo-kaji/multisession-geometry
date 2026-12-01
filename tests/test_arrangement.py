from itertools import combinations

import numpy as np
import pytest

from multisession_geometry.arrangement import arrangement_distances


def test_broadcast_distances_match_explicit_pearson_pairs():
    rng = np.random.default_rng(123)
    reference = rng.normal(size=(3, 1, 8))
    repeats = rng.normal(size=(3, 2, 4, 8))
    result = arrangement_distances(reference, repeats)
    for item, condition in np.ndindex(3, 2):
        rows = repeats[item, condition]
        against_ref = [1 - np.corrcoef(reference[item, 0], row)[0, 1] for row in rows]
        between = [1 - np.corrcoef(a, b)[0, 1] for a, b in combinations(rows, 2)]
        a, b = np.mean(against_ref), np.mean(between)
        np.testing.assert_allclose(
            [field[item, condition] for field in result], [a, b, (a - b) / (a + b)]
        )
    # The reference can also contribute leading dimensions absent in repeats.
    broadcast = arrangement_distances(reference[:, 0], repeats[0, 0])
    assert all(field.shape == (3,) for field in broadcast)
    np.testing.assert_allclose(broadcast.repeat_distance, result.repeat_distance[0, 0])


def test_undefined_profiles_are_excluded_from_each_mean():
    ref = np.array([1, 3, -2])
    rows = np.array([ref, [-1, -3, 2], [0, 0, 0], [3, np.nan, 2]])
    np.testing.assert_allclose(arrangement_distances(ref, rows), [1, 2, -1 / 3])
    missing_reference = arrangement_distances([0, 0, 0], rows)
    np.testing.assert_allclose(missing_reference, [np.nan, 2, np.nan], equal_nan=True)
    only_one = arrangement_distances(ref, rows[1:])
    np.testing.assert_allclose(only_one, [2, np.nan, np.nan], equal_nan=True)
    for empty in (rows[2:], rows[:0]):
        assert np.isnan(arrangement_distances(ref, empty)).all()


def test_identical_patterns_have_zero_distances_and_undefined_index():
    ref = np.array([0.12, 0.65, -0.22, 0.74])
    result = arrangement_distances(ref, [ref] * 55)
    np.testing.assert_equal(result, [0, 0, np.nan])
    # Shifts and positive changes of scale preserve the Pearson profile.
    assert np.isnan(arrangement_distances(ref, [ref + 0.2, ref * 3]).index)


@pytest.mark.parametrize(
    "reference,repeats",
    [
        ([1, 2], [2, 3]),
        ([1, 2], [[2, 3, 4]]),
        ([1], [[2]]),
        ([1, np.inf], [[2, 3]]),
        ([1, 2], [[2, np.inf]]),
        ([1, 2j], [[2, 3]]),
    ],
)
def test_invalid_response_profiles(reference, repeats):
    with pytest.raises(ValueError):
        arrangement_distances(reference, repeats)
