import numpy as np
import pytest

from scripts.analyze_canonical_forward_patterns import (
    align_selected_signs,
    fit_forward_model,
    fit_specific_given_common,
    task_topography_correlations,
)


def test_forward_model_recovers_joint_activation_patterns():
    rng = np.random.default_rng(12)
    n = 8_000
    correlation = np.array([
        [1.0, 0.55, 0.20],
        [0.55, 1.0, 0.35],
        [0.20, 0.35, 1.0],
    ])
    Y = rng.normal(size=(n, 3)) @ np.linalg.cholesky(correlation).T
    A_true = np.array([
        [1.0, 0.0, 0.4],
        [0.2, 1.0, -0.3],
        [-0.5, 0.3, 1.0],
        [0.7, -0.8, 0.1],
    ])
    X = Y @ A_true.T + 0.01 * rng.normal(size=(n, 4))
    fit = fit_forward_model(X, Y, alphas=(1e-6, 1e-4, 1e-2, 1.0), n_blocks=5)
    expected = A_true * Y.std(axis=0, keepdims=True)
    np.testing.assert_allclose(fit["patterns"], expected, rtol=0.03, atol=0.03)
    assert fit["cv_r2"] > 0.99
    assert fit["patterns"].shape == (4, 3)


def test_forward_model_rejects_invalid_inputs():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 3))
    Y = rng.normal(size=(100, 2))
    with pytest.raises(ValueError):
        fit_forward_model(X, Y, alphas=(0.0,))
    with pytest.raises(ValueError):
        fit_forward_model(X, Y, n_blocks=1)
    with pytest.raises(ValueError):
        fit_forward_model(X, Y[:-1])


def test_sign_alignment_flips_only_selected_direction_signs():
    reference = np.stack([np.eye(6, 2), np.eye(6, 2)[::-1].copy()])
    W = -reference.copy()
    selected = np.array([1, 0])
    aligned = align_selected_signs(W, reference, selected)
    np.testing.assert_allclose(aligned, reference)
    np.testing.assert_allclose(
        np.linalg.norm(aligned, axis=1), np.linalg.norm(W, axis=1),
    )


def test_specific_refit_and_topography_correlation_shapes():
    class Arrays:
        def __init__(self):
            self.files = [f"R__U__{s}__{c}" for s in range(3) for c in range(2)]
            rng = np.random.default_rng(30)
            self.data = {
                key: np.linalg.qr(rng.normal(size=(50, 20)))[0]
                for key in self.files
            }

        def __getitem__(self, key):
            return self.data[key]

    model = fit_specific_given_common(
        Arrays(), np.eye(50, 2), subjects=[0, 2], C=2, k=2, max_specific=4,
    )
    assert len(model["W_selected"]) == 2
    assert model["W_selected"][0].shape == (50, 2)
    weights = np.random.default_rng(4).normal(size=(3, 2, 8, 2))
    metrics = task_topography_correlations(weights)
    assert len(metrics["by_subject_signed"]) == 3
    assert len(metrics["mean_absolute"]) == 2


def test_time_block_cv_matches_direct_regression():
    rng = np.random.default_rng(91)
    n, p, m = 500, 4, 3
    X = rng.normal(size=(n, p))
    Y = rng.normal(size=(n, m))
    # Deriva por bloques para comprobar centrado/escala solo con entrenamiento.
    X += np.repeat(np.arange(5), 100)[:, None]
    Y += np.repeat(np.arange(5), 100)[:, None]
    alphas = (1e-3, 0.1, 10.0)
    fit = fit_forward_model(X, Y, alphas=alphas, n_blocks=5)

    direct = np.zeros(len(alphas))
    baseline = 0.0
    for val in np.array_split(np.arange(n), 5):
        train = np.setdiff1d(np.arange(n), val)
        mx, my = X[train].mean(axis=0), Y[train].mean(axis=0)
        sd = Y[train].std(axis=0)
        Xt, Yt = X[train] - mx, (Y[train] - my) / sd
        Xv, Yv = X[val] - mx, (Y[val] - my) / sd
        baseline += len(val) * np.mean(Xv ** 2)
        B = Xt.T @ Yt / len(train)
        C = Yt.T @ Yt / len(train)
        for j, alpha in enumerate(alphas):
            A = np.linalg.solve(C + alpha * np.eye(m), B.T).T
            direct[j] += len(val) * np.mean((Xv - Yv @ A.T) ** 2)
    direct /= n
    baseline /= n
    np.testing.assert_allclose(fit["cv_mse_by_alpha"], direct, rtol=1e-10, atol=1e-10)
    expected_r2 = 1.0 - direct[np.argmin(direct)] / baseline
    assert fit["cv_r2"] == pytest.approx(expected_r2, rel=1e-10)
