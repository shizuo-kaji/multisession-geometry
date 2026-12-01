import numpy as np
import pytest

from multisession_geometry import complete_kernel, merge_observations


def test_merge_maps_shuffled_partial_blocks_and_averages_repeats():
    ids = [[2, 0], [1, 2], [2, 0]]
    blocks = [
        [[9, 3], [3, 1]],
        [[4, 6], [6, 11]],
        [[10, np.nan], [np.nan, 3]],
    ]
    expected = [[2, np.nan, 3], [np.nan, 4, 6], [3, 6, 10]]
    np.testing.assert_allclose(merge_observations(blocks, ids), expected)


@pytest.mark.parametrize("scale", [1e-12, 1.0, 1e12])
def test_rank_two_completion_of_unseen_pairs_from_overlapping_views(scale):
    # No global anchor. Each successive pair of sessions shares a rank-two basis.
    latent = np.random.default_rng(37).normal(size=(10, 2))
    truth = scale * (latent @ latent.T)
    ids = [np.arange(4), np.arange(2, 7), np.arange(5, 10)]
    observed = merge_observations([truth[np.ix_(idx, idx)] for idx in ids], ids)
    assert np.isnan(observed[0, -1])
    estimated = complete_kernel(observed, rank=2)
    np.testing.assert_allclose(estimated / scale, truth / scale, atol=5e-5)
    assert np.linalg.matrix_rank(estimated) == 2
    assert np.min(np.linalg.eigvalsh(estimated)) >= -1e-12 * scale


def test_refinement_uses_observed_pairs_and_leaves_its_inputs_intact():
    rng = np.random.default_rng(14)
    latent = rng.normal(size=(12, 3))
    truth = latent @ latent.T
    observed = truth.copy()
    observed[2, 8] = observed[8, 2] = np.nan
    initial = latent + rng.normal(scale=0.2, size=latent.shape)
    start = initial.copy()
    estimate = complete_kernel(observed, rank=3, initial=initial)
    np.testing.assert_allclose(estimate, truth, atol=1e-5)
    np.testing.assert_array_equal(initial, start)
    assert np.isnan(observed[2, 8])


def test_distinguishes_zero_pairs_from_missing_pairs():
    assert np.array_equal(complete_kernel(np.zeros((3, 3)), rank=1), np.zeros((3, 3)))
    with pytest.raises(ValueError, match="connect"):
        complete_kernel([[1, np.nan], [np.nan, 1]], rank=1)


def test_zero_cross_terms_do_not_hide_a_positive_observed_norm():
    observed = np.array([[4, 0, np.nan], [0, 0, 0], [np.nan, 0, 1]])
    estimated = complete_kernel(observed, rank=1)
    mask = np.isfinite(observed)
    np.testing.assert_allclose(estimated[mask], observed[mask], atol=1e-8)


def test_merge_rejects_invalid_ids_and_asymmetric_observations():
    for ids in [[1, 2], [0, 0], [0.0, 1.0], [0]]:
        with pytest.raises(ValueError):
            merge_observations([np.eye(2)], [ids])
    with pytest.raises(ValueError, match="symmetric"):
        merge_observations([[[1, 0], [np.nan, 1]]], [[0, 1]])
    with pytest.raises(ValueError, match="finite"):
        complete_kernel([[np.inf]], rank=1)
    with pytest.raises(ValueError, match="rank"):
        complete_kernel(np.eye(2), rank=3)
    with pytest.raises(ValueError, match="initial"):
        complete_kernel(np.eye(2), rank=1, initial=np.zeros((2, 1)))
