import numpy as np
import pytest

from multisession_geometry.model import GCCA


def test_ridge_solution_matches_direct_maxvar_problem():
    rng = np.random.default_rng(48)
    views = [rng.normal(size=(18, d)) for d in (3, 7, 5)]
    # A duplicate column forces the numerical rank below the feature count.
    views[1] = np.column_stack([views[1], views[1][:, 0]])
    ridge = 0.34
    model = GCCA(n_components=2, ridge=ridge)
    predictions = model.fit_transform(views)

    smoother = np.zeros((18, 18))
    for matrix, prediction in zip(views, predictions):
        centered = matrix - matrix.mean(axis=0)
        penalty = ridge * np.sum(centered**2) / np.linalg.matrix_rank(centered)
        gram = centered.T @ centered + penalty * np.eye(centered.shape[1])
        projection = centered @ np.linalg.solve(gram, centered.T)
        smoother += projection
        np.testing.assert_allclose(prediction, projection @ model.consensus_, atol=1e-12)

    eigenvalues = np.linalg.eigvalsh(smoother)[::-1][:2]
    np.testing.assert_allclose(model.eigenvalues_, eigenvalues)
    np.testing.assert_allclose(smoother @ model.consensus_, model.consensus_ * eigenvalues)
    np.testing.assert_allclose(np.cov(model.consensus_.T), np.eye(2), atol=1e-12)
    np.testing.assert_allclose(model.consensus_.mean(axis=0), 0, atol=1e-12)


def test_out_of_sample_alignment_on_different_rank_deficient_views():
    rng = np.random.default_rng(7)
    latent = rng.normal(size=(20, 3))
    views = [
        latent @ rng.normal(size=(3, d)) + rng.normal(size=d)
        for d in (4, 9, 17)
    ]
    model = GCCA(n_components=3, ridge=0).fit([x[:12] for x in views])
    held_out = [model.transform(x[12:], view=i) for i, x in enumerate(views)]
    for projected in held_out[1:]:
        np.testing.assert_allclose(projected, held_out[0], atol=1e-12)
    np.testing.assert_allclose(model.eigenvalues_, 3, atol=1e-12)
    np.testing.assert_allclose(
        model.transform(views[0][12:13], view=0), held_out[0][:1]
    )


def test_changing_view_units_and_origin_preserves_predictions():
    rng = np.random.default_rng(94)
    x, y = rng.normal(size=(20, 7)), rng.normal(size=(20, 4))
    first = GCCA(2).fit([x[:13], y[:13]])
    scaled = 10 * x - np.arange(7)
    second = GCCA(2).fit([scaled[:13], y[:13]])
    np.testing.assert_allclose(first.eigenvalues_, second.eigenvalues_)
    np.testing.assert_allclose(
        first.transform(x[13:], view=0), second.transform(scaled[13:], view=0)
    )


def test_centering_with_small_variations_on_a_large_baseline():
    x = 1e16 + np.array([[0, 0], [0, 2], [2, 2], [0, 6]])
    y = [[1, 2], [3, 3], [4, 8], [5, 9]]
    model = GCCA().fit([x, y])
    np.testing.assert_allclose(model.consensus_.mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(model.transform(x, view=0).mean(axis=0), 0, atol=1e-12)


def test_rank_cutoff_respects_single_precision_measurements():
    rng = np.random.default_rng(6)
    latent = rng.normal(size=(18, 2)).astype(np.float32)
    matrix = latent @ rng.normal(size=(2, 9)).astype(np.float32)
    with pytest.raises(ValueError, match="rank 2"):
        GCCA(3, ridge=0).fit([matrix, matrix])


def test_invalid_views_and_projection_requests():
    x = np.eye(3)
    with pytest.raises(RuntimeError, match="fit"):
        GCCA().transform(x, view=0)
    invalid = [
        ([x], "two views"),
        ([x[:1], x[:1]], "two matched rows"),
        ([x, x[:2]], "same matched rows"),
        ([x, np.full((3, 2), 0.7)], "rank 0"),
        ([x, x[:, :1]], "rank 1"),
        ([x, np.full((3, 2), np.nan)], "finite"),
        ([x, x.astype(complex)], "real"),
    ]
    model = GCCA().fit([x, x])
    old_weights = model.weights_
    for views, message in invalid:
        with pytest.raises(ValueError, match=message):
            model.fit(views)
        assert model.weights_ is old_weights
    with pytest.raises(ValueError, match="3 features"):
        model.transform(x[:, :2], view=0)
    for view in (-1, 2, 0.5, True):
        with pytest.raises(ValueError, match="view"):
            model.transform(x, view=view)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_components": 0}, {"n_components": 1.5}, {"n_components": True},
        {"ridge": -1}, {"ridge": np.inf}, {"ridge": np.nan}, {"ridge": True},
    ],
)
def test_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        GCCA(**kwargs)
