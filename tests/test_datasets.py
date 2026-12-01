import numpy as np
import pytest

from multisession_geometry import make_synthetic_views, merge_observations, nystrom_features, pairwise_kernel


def test_synthetic_sessions_have_known_gram_and_reproducible_measurements():
    sample = make_synthetic_views(seed=17, noise=0, private_sizes=(1, 4, 2))
    truth = pairwise_kernel(sample.latent)
    blocks = [pairwise_kernel(view) for view in sample.views]
    for ids, block in zip(sample.indices, blocks):
        np.testing.assert_allclose(block, truth[np.ix_(ids, ids)], atol=1e-12)
    observed = merge_observations(blocks, sample.indices)
    assert np.triu(np.isnan(observed), 1).sum() == 1 * 4 + 1 * 2 + 4 * 2
    features = nystrom_features([block[:, :sample.n_common] for block in blocks])
    np.testing.assert_allclose(features @ features.T, truth, atol=1e-12)

    noisy = make_synthetic_views(seed=11)
    repeated = make_synthetic_views(seed=11)
    np.testing.assert_array_equal(noisy.latent, repeated.latent)
    for first, second in zip(noisy.views, repeated.views):
        np.testing.assert_array_equal(first, second)


def test_clean_and_noisy_sessions_share_latent_truth_even_with_empty_private_block():
    settings = dict(n_common=4, private_sizes=(0, 2), seed=11)
    clean = make_synthetic_views(noise=0, **settings)
    noisy = make_synthetic_views(noise=0.2, **settings)
    np.testing.assert_array_equal(clean.latent, noisy.latent)
    for ids, expected_count in zip(clean.indices, (4, 6)):
        np.testing.assert_array_equal(ids, np.arange(expected_count))
    assert not np.array_equal(clean.views[0], noisy.views[0])


@pytest.mark.parametrize("kwargs", [
    {"private_sizes": (3,)}, {"private_sizes": (3, -1)}, {"n_common": 0},
    {"n_features": 2, "n_latent": 3}, {"noise": -1}, {"noise": True},
])
def test_impossible_simulation_parameters(kwargs):
    with pytest.raises(ValueError):
        make_synthetic_views(**kwargs)
