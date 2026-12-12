import numpy as np
import pytest

from scripts.analyze_canonical_forward_patterns import (
    _block_moments,
    fit_forward_model,
)
from scripts.validate_canonical_forward_patterns import (
    combine_adjacent_blocks,
    evaluate_ablations,
    fit_from_moments,
    fit_patterns_at_alpha,
    split_half_block_groups,
    split_half_metrics,
    subset_block_moments,
    temporal_moment_blocks,
)


def _moment_blocks(X, Y, n_blocks=10):
    return [
        _block_moments(X, Y, indices)
        for indices in np.array_split(np.arange(X.shape[0]), n_blocks)
    ]


def test_moment_cv_exactly_matches_direct_forward_fit():
    rng = np.random.default_rng(91)
    n = 600
    X = rng.normal(size=(n, 4))
    Y = rng.normal(size=(n, 3))
    X += np.repeat(np.arange(6), 100)[:, None]
    Y += np.repeat(np.arange(6), 100)[:, None]
    alphas = (1e-3, 0.1, 10.0)
    direct = fit_forward_model(X, Y, alphas=alphas, n_blocks=5)
    fine = _moment_blocks(X, Y)
    optimized = fit_from_moments(combine_adjacent_blocks(fine), alphas)
    np.testing.assert_allclose(
        optimized["cv_mse_by_alpha"], direct["cv_mse_by_alpha"],
        rtol=1e-11, atol=1e-11,
    )
    np.testing.assert_allclose(optimized["patterns"], direct["patterns"],
                               rtol=1e-11, atol=1e-11)
    assert optimized["cv_r2"] == pytest.approx(direct["cv_r2"], rel=1e-11)
    assert optimized["alpha"] == direct["alpha"]


def test_temporal_blocks_preserve_uneven_original_cv_folds():
    rng = np.random.default_rng(19)
    X = rng.normal(size=(62, 4))
    Y = rng.normal(size=(62, 3))
    alphas = (1e-3, 0.1, 10.0)
    direct = fit_forward_model(X, Y, alphas=alphas, n_blocks=3)
    fine, cv = temporal_moment_blocks(X, Y, n_cv=3)
    assert len(fine) == 6
    optimized = fit_from_moments(cv, alphas)
    np.testing.assert_allclose(
        optimized["cv_mse_by_alpha"], direct["cv_mse_by_alpha"],
        rtol=1e-11, atol=1e-11,
    )
    np.testing.assert_allclose(optimized["patterns"], direct["patterns"],
                               rtol=1e-11, atol=1e-11)
    assert optimized["alpha"] == direct["alpha"]


def test_split_half_groups_balance_early_and_late_segments():
    blocks = [{"id": i} for i in range(10)]
    groups = split_half_block_groups(blocks)
    assert [[b["id"] for b in group] for group in groups] == [
        [0, 3, 4, 7, 8], [1, 2, 5, 6, 9],
    ]
    assert len(groups[0]) == len(groups[1]) == 5


def test_fixed_alpha_moment_fit_matches_full_direct_fit():
    rng = np.random.default_rng(12)
    X = rng.normal(size=(500, 5))
    Y = rng.normal(size=(500, 3))
    direct = fit_forward_model(X, Y, alphas=(0.01,), n_blocks=5)
    blocks = combine_adjacent_blocks(_moment_blocks(X, Y))
    fixed = fit_patterns_at_alpha(blocks, 0.01)
    np.testing.assert_allclose(fixed["patterns"], direct["patterns"],
                               rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(fixed["mode_sd"], direct["mode_sd"],
                               rtol=1e-11, atol=1e-11)


def test_subset_moments_matches_direct_subset_computation():
    rng = np.random.default_rng(22)
    X = rng.normal(size=(100, 4))
    Y = rng.normal(size=(100, 6))
    columns = np.array([0, 2, 5])
    original = [_block_moments(X, Y, np.arange(100))]
    subset = subset_block_moments(original, columns)[0]
    direct = _block_moments(X, Y[:, columns], np.arange(100))
    for key in ("n", "sx", "sy", "xx", "xy", "yy"):
        np.testing.assert_array_equal(subset[key], direct[key])


def test_split_half_detects_reliable_within_and_distinct_cross_patterns():
    rng = np.random.default_rng(4)
    basis = np.linalg.qr(rng.normal(size=(12, 4)))[0]
    ec, ma = basis[:, :2], basis[:, 2:]
    patterns = np.empty((2, 2, 12, 2))
    for h in range(2):
        patterns[0, h] = ec + 0.001 * rng.normal(size=ec.shape)
        patterns[1, h] = ma + 0.001 * rng.normal(size=ma.shape)
    metrics = split_half_metrics(patterns)
    assert np.all(metrics["within"] > 0.99)
    assert np.all(np.abs(metrics["cross_mean"]) < 0.2)
    assert np.all(metrics["contrast"] > 0.8)
    assert metrics["cross_by_half"].shape == (2, 2, 2)


def test_ablation_recovers_unique_contribution_and_null_percentile():
    rng = np.random.default_rng(34)
    n = 2_000
    Y = rng.normal(size=(n, 6))
    A = np.zeros((4, 6))
    A[:, :4] = rng.normal(size=(4, 4))
    # CSD1 y CSD2 (columnas 4 y 5) aportan señal; los otros pares no.
    A[:, 4] = np.array([1.5, -0.5, 0.8, 0.2])
    A[:, 5] = np.array([-0.4, 1.2, 0.3, 0.7])
    X = Y @ A.T + 0.01 * rng.normal(size=(n, 4))
    blocks = combine_adjacent_blocks(_moment_blocks(X, Y))
    result = evaluate_ablations(
        blocks, selected_columns=(4, 5), comparison_columns=(2, 3),
        alphas=(1e-6, 1e-3),
    )
    assert result["delta_r2"].shape == (3,)
    assert result["null_delta_r2"].shape == (1,)
    assert result["delta_r2"][2] > 0.1
    assert result["delta_r2"][2] > result["null_delta_r2"][0]
    assert result["both_percentile"] == 1.0
    assert result["null_pairs"].tolist() == [[2, 3]]


def test_validation_rejects_invalid_block_and_split_inputs():
    with pytest.raises(ValueError):
        combine_adjacent_blocks([{}] * 3)
    with pytest.raises(ValueError):
        split_half_metrics(np.zeros((2, 3, 4, 2)))
    with pytest.raises(ValueError):
        fit_patterns_at_alpha([], 0.0)
