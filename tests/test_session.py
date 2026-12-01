from itertools import combinations

import numpy as np
import pytest

from multisession_geometry import fit_session_embeddings


def _on_circle(angles):
    return np.column_stack([np.cos(angles), np.sin(angles)])


def test_chain_of_overlaps_recovers_cross_session_pairs_in_input_order():
    # Every neighboring pair shares a basis, but no ID belongs to all sessions.
    points = _on_circle([-0.8, 1.0, 0.5, 1.5, 2.0, -0.1, -2.3, 1.3, 0.35])
    ids = [np.array([5, 3, 0, 7]), np.array([2, 5, 7, 1, 4]), np.array([4, 6, 2, 8])]
    blocks = [points[idx] @ points[idx].T for idx in ids]
    fits = fit_session_embeddings(blocks, ids, rank=2)
    assert isinstance(fits, tuple)
    assert [z.shape for z in fits] == [(4, 2), (5, 2), (4, 2)]
    # Products are invariant to the fitted coordinates' common rotation.
    for i, za in enumerate(fits):
        for j, zb in enumerate(fits):
            np.testing.assert_allclose(za @ zb.T, points[ids[i]] @ points[ids[j]].T, atol=1e-4)


def test_flexible_fit_predicts_session_specific_held_out_pair_without_shrinking():
    rng = np.random.default_rng(39)
    base = np.array([-0.9, -0.3, 0.0, 0.7, 1.3, 2.2, 2.9])
    ids = [np.arange(len(base)), np.arange(len(base))]
    local = []
    truth = []
    for drift in (-0.65, 0.65):
        angles = base + rng.normal(0, 0.025, size=len(base))
        angles[1] += drift
        points = _on_circle(angles)
        gram = points @ points.T
        truth.append(gram[1, 4])
        gram[1, 4] = gram[4, 1] = np.nan  # Withhold in *both* copies of the pair.
        local.append(gram)
    original = [block.copy() for block in local]
    weak = fit_session_embeddings(local, ids, rank=2, alignment=0.01)
    strong = fit_session_embeddings(local, ids, rank=2, alignment=12.0)

    for factors in (weak, strong):
        for z in factors:
            np.testing.assert_allclose(np.linalg.norm(z, axis=1), 1.0, atol=1e-10)
    for current, before in zip(local, original):
        np.testing.assert_array_equal(current, before)
    # A single prediction for both sessions cannot beat this squared error.
    shared_mse_floor = np.var(truth)
    weak_predictions = np.array([z[1] @ z[4] for z in weak])
    assert np.mean((weak_predictions - truth) ** 2) < 0.1 * shared_mse_floor
    weak_disagreement = np.mean((weak[0] - weak[1]) ** 2)
    strong_disagreement = np.mean((strong[0] - strong[1]) ** 2)
    assert strong_disagreement < 0.1 * weak_disagreement


def test_a_fully_missing_copy_can_align_through_another_session():
    points = _on_circle([0.1, 0.8, 1.6, -1.0])
    block = points @ points.T
    sparse = block.copy()
    sparse[0, :] = sparse[:, 0] = np.nan
    first, second = fit_session_embeddings([block, sparse], [np.arange(4)] * 2, rank=2)
    np.testing.assert_allclose(second[0] @ first.T, block[0], atol=1e-4)


def test_nearly_hard_alignment_still_optimizes_common_directions():
    rng = np.random.default_rng(69)
    base = rng.normal(size=(20, 3))
    blocks = []
    for _ in range(3):
        points = base + rng.normal(scale=0.9, size=base.shape)
        points /= np.linalg.norm(points, axis=1, keepdims=True)
        blocks.append(points @ points.T)
    fits = fit_session_embeddings(blocks, [np.arange(len(base))] * 3, rank=3, alignment=1e8)
    common = np.mean(fits, axis=0)
    common /= np.linalg.norm(common, axis=1, keepdims=True)
    for z in fits:
        np.testing.assert_allclose(z, common, atol=1e-7)
    # Moving all copies together costs no alignment loss in the tied limit.
    # The projected derivative of the mean-block squared error must vanish.
    gradient = (common @ common.T - np.mean(blocks, axis=0)) @ common
    tangent = gradient - np.sum(gradient * common, axis=1, keepdims=True) * common
    np.testing.assert_allclose(tangent, 0, atol=1e-4)


def test_rejects_disconnected_sessions_duplicate_ids_and_asymmetric_masks():
    block = np.eye(3)
    with pytest.raises(ValueError):
        fit_session_embeddings([block, block], [[0, 1, 2], [3, 4, 5]], rank=2)
    with pytest.raises(ValueError):
        fit_session_embeddings([block, block], [[0, 1, 2], [0, 1, 1]], rank=2)
    asymmetric = block.copy()
    asymmetric[0, 1] = np.nan
    with pytest.raises(ValueError):
        fit_session_embeddings([block, asymmetric], [[0, 1, 2]] * 2, rank=2)
    for value, position in [(1.1, (0, 1)), (0.7, (1, 1))]:
        invalid = block.copy()
        a, b = position
        invalid[a, b] = invalid[b, a] = value
        with pytest.raises(ValueError):
            fit_session_embeddings([block, invalid], [[0, 1, 2]] * 2, rank=2)


def test_fitted_rows_are_stationary_for_the_advertised_pair_weights():
    # Unequal session sizes and IDs with two or three copies distinguish the
    # pooled pair means from per-session means or a designated reference.
    ids = [np.array([3, 4, 0, 1, 2]), np.array([2, 1, 0, 3]), np.array([0, 2, 4])]
    base = np.array([-0.7, 0.1, 1.3, 2.8, -1.8])
    rng = np.random.default_rng(57)
    blocks = []
    for idx in ids:
        points = _on_circle(base[idx] + rng.normal(0, 0.23, len(idx)))
        block = points @ points.T
        np.fill_diagonal(block, np.nan)
        blocks.append(block)
    blocks[0][1, 3] = blocks[0][3, 1] = np.nan
    weight = 0.2
    fits = fit_session_embeddings(blocks, ids, rank=2, alignment=weight)

    n_observed = sum(
        np.isfinite(block[np.triu_indices(len(block), 1)]).sum() for block in blocks
    )
    gradients = []
    for block, z in zip(blocks, fits):
        error = np.nan_to_num(z @ z.T - block)
        gradients.append(2.0 * (error @ z) / n_observed)
    copies = {}
    for session, idx in enumerate(ids):
        for row, item in enumerate(idx):
            copies.setdefault(item, []).append((session, row))
    shared = [pair for entries in copies.values() for pair in combinations(entries, 2)]
    for (i, a), (j, b) in shared:
        term = 2 * weight * (fits[i][a] - fits[j][b]) / len(shared)
        gradients[i][a] += term
        gradients[j][b] -= term
    for z, gradient in zip(fits, gradients):
        # In two dimensions the unit circle has one tangent direction per row.
        tangent = np.column_stack([-z[:, 1], z[:, 0]])
        np.testing.assert_allclose(np.sum(tangent * gradient, axis=1), 0, atol=1e-5)


@pytest.mark.parametrize("kwargs", [
    {"rank": 1}, {"rank": 2.5}, {"rank": 2, "alignment": -1},
    {"rank": 2, "alignment": np.nan}, {"rank": 2, "max_iter": 0},
])
def test_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        fit_session_embeddings([np.eye(3)] * 2, [[0, 1, 2]] * 2, **kwargs)
