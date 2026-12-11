from pathlib import Path

import numpy as np
import pytest

from scripts.analyze_canonical_specific_influence import (
    least_shared_canonical,
    orthogonalize_residual,
    partial_channel_influence,
    raw_channel_influence,
    validate_output_dir,
)


def test_least_shared_canonical_selects_orthogonal_tail():
    W0 = np.eye(8, 4)
    W1 = np.column_stack([np.eye(8)[:, 0], np.eye(8)[:, 1],
                          np.eye(8)[:, 4], np.eye(8)[:, 5]])
    out = least_shared_canonical([W0, W1], k=2)
    assert out["selected_indices"].tolist() == [3, 2]
    assert out["Q_selected"] == pytest.approx(0.0)
    np.testing.assert_allclose(out["canonical_correlations"], [1, 1, 0, 0],
                               atol=1e-12)
    for W in out["W_selected"]:
        np.testing.assert_allclose(W.T @ W, np.eye(2), atol=1e-12)


def test_residual_basis_is_orthonormal_and_orthogonal_to_common():
    rng = np.random.default_rng(42)
    W0, _ = np.linalg.qr(rng.normal(size=(12, 3)))
    U, _ = np.linalg.qr(rng.normal(size=(12, 6)))
    Ur = orthogonalize_residual(U, W0)
    np.testing.assert_allclose(Ur.T @ Ur, np.eye(Ur.shape[1]), atol=1e-10)
    np.testing.assert_allclose(W0.T @ Ur, np.zeros((3, Ur.shape[1])), atol=1e-10)


def test_partial_influence_removes_shared_time_course():
    rng = np.random.default_rng(7)
    n = 20_000
    Z = rng.normal(size=(2, n))
    X = (2.0 * Z[0] - 0.5 * Z[1] + 0.01 * rng.normal(size=n))[None, :]
    Y = (3.0 * Z[0] + Z[1] + 0.01 * rng.normal(size=n))[None, :]
    _, raw_corr = raw_channel_influence(X, Y)
    _, partial_corr, diagnostics = partial_channel_influence(X, Y, Z)
    assert abs(raw_corr[0, 0]) > 0.80
    assert abs(partial_corr[0, 0]) < 0.02
    assert diagnostics["specific_residual_variance_fraction"].shape == (Y.shape[0],)
    assert diagnostics["specific_residual_variance_fraction"][0] < 1e-4
    assert diagnostics["controls_rank"] == 2


def test_output_must_be_independent_from_input():
    source = Path("/tmp/results/test_retest_gedai_super_subject")
    validate_output_dir(source, Path("/tmp/results/test_retest_gedai_canonical_specific"))
    with pytest.raises(ValueError):
        validate_output_dir(source, source / "canonical")
    with pytest.raises(ValueError):
        validate_output_dir(source, source.parent)
