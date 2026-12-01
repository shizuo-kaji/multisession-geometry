import numpy as np
import pytest

from multisession_geometry.kernels import nystrom_features, pairwise_kernel


def test_linear_recovery_with_singular_landmarks_and_unequal_sessions():
    rng = np.random.default_rng(80)
    anchors = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 0.0]])
    unique = [rng.normal(size=(n, 2)) for n in (2, 0, 4)]
    columns = [pairwise_kernel(np.vstack([anchors, x]), anchors) for x in unique]
    factor = nystrom_features(columns)
    full = np.vstack([anchors, *unique])
    assert factor.shape == (len(full), 2)
    np.testing.assert_allclose(factor @ factor.T, full @ full.T, atol=1e-13)


def test_pooled_landmarks_and_rank_cutoff_match_direct_pseudoinverse():
    a = np.array([[2, 0], [0, 0.02], [3, 2]])
    b = np.array([[4, 0], [0, 0.04], [5, 1], [1, 4]])
    pooled = (a[:2] + b[:2]) / 2
    stacked = np.vstack([pooled, a[2:], b[2:]])
    for relative_tolerance, rank in [(0.001, 2), (0.05, 1)]:
        z = nystrom_features((a, b), rtol=relative_tolerance)
        expected = stacked @ np.linalg.pinv(pooled, rcond=relative_tolerance) @ stacked.T
        assert z.shape == (5, rank)
        np.testing.assert_allclose(z @ z.T, expected)
    empty_factor = nystrom_features([np.zeros((4, 2))])
    assert empty_factor.shape == (4, 0)


def test_float32_input_precision_sets_default_cutoff():
    x = np.random.default_rng(17).normal(size=(20, 3)).astype("float32")
    z = nystrom_features([x @ x[:12].T])
    assert z.shape == (len(x), 3)
    np.testing.assert_allclose(z @ z.T, x @ x.T, atol=2e-6)


@pytest.mark.parametrize("scale", [1e308, np.nextafter(0.0, 1.0)])
def test_landmark_factor_is_invariant_to_kernel_units(scale):
    # The largest eigenvalue can exceed float64 even when every Gram entry fits.
    columns = np.full((3, 2), scale)
    z = nystrom_features([columns]) / np.sqrt(scale)
    assert z.shape == (3, 1)
    np.testing.assert_allclose(z @ z.T, np.ones((3, 3)))


def test_pairwise_metrics_match_reference_and_accept_cross_kernels():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(5, 6))
    y = rng.normal(size=(9, 6))
    expected_cosine = (x @ y.T) / np.outer(
        np.linalg.norm(x, axis=1), np.linalg.norm(y, axis=1)
    )
    expected_correlation = np.corrcoef(np.vstack([x, y]))[:5, 5:]
    np.testing.assert_allclose(pairwise_kernel(x, y, metric="linear"), x @ y.T)
    np.testing.assert_allclose(pairwise_kernel(x, y, metric="cosine"), expected_cosine)
    np.testing.assert_allclose(pairwise_kernel(x, y, metric="correlation"), expected_correlation)
    # Distances remain representable despite an offset that defeats the Gram identity.
    shifted = (2.0**28 + np.arange(3))[:, None]
    expected_rbf = np.exp(-((shifted - shifted.T) ** 2) / 8)
    np.testing.assert_allclose(pairwise_kernel(shifted, metric="rbf", sigma=2), expected_rbf)


def test_invalid_kernel_inputs_are_reported():
    with pytest.raises(ValueError, match="symmetric"):
        nystrom_features([[[1, 1], [0, 1]]])
    with pytest.raises(ValueError, match="positive semidefinite"):
        nystrom_features([[[1, 2], [2, 1]]])
    with pytest.raises(ValueError, match="aligned landmark"):
        nystrom_features([np.eye(3), np.eye(2)])
    with pytest.raises(ValueError, match="at least one"):
        nystrom_features([])
    with pytest.raises(ValueError, match="nonzero"):
        pairwise_kernel([[0, 0]], metric="cosine")
    with pytest.raises(ValueError, match="nonconstant"):
        pairwise_kernel([[1.0, 1.0]], metric="correlation")
    with pytest.raises(ValueError, match="sigma"):
        pairwise_kernel(np.eye(2), metric="rbf", sigma=0)
    with pytest.raises(ValueError, match="feature dimension"):
        pairwise_kernel(np.eye(2), np.eye(3))
    with pytest.raises(ValueError, match="nonfinite"):
        nystrom_features([[[np.nan]]])
    with pytest.raises(ValueError, match="rtol"):
        nystrom_features([np.eye(2)], rtol=-0.1)
