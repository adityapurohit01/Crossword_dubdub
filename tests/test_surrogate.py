"""Synthetic planted-weight recovery and Brier calibration tests for Bayesian surrogate."""

from __future__ import annotations

import numpy as np

from xword.creator.surrogate import BayesianLogisticSurrogate, brier_score, sigmoid
from xword.models import CreatorState, SurrogateObservation


def test_planted_weight_recovery_and_brier_improvement() -> None:
    """Newton MAP + Laplace recovers planted signs, shrinks variance, and improves Brier."""
    rng = np.random.default_rng(123)
    n_features = 10
    w_true = np.array([0.3, 1.8, 2.2, 0.9, -0.7, -1.6, 1.1, -0.5, 2.5, 0.6], dtype=np.float64)

    X_train = rng.normal(0.0, 1.0, size=(150, n_features))
    X_train[:, 0] = 1.0
    p_train = sigmoid(X_train @ w_true)
    y_train = (rng.random(150) < p_train).astype(np.float64)

    X_test = rng.normal(0.0, 1.0, size=(300, n_features))
    X_test[:, 0] = 1.0
    p_test_true = sigmoid(X_test @ w_true)
    y_test = (rng.random(300) < p_test_true).astype(np.float64)

    surrogate = BayesianLogisticSurrogate(n_features=n_features, prior_variance=2.0)
    # Uncalibrated baseline predicts 0.5 everywhere
    brier_before = brier_score(y_test, surrogate.predict_proba(X_test))

    surrogate.fit(X_train, y_train)
    brier_after = brier_score(y_test, surrogate.predict_proba(X_test))

    assert brier_after < brier_before - 0.05
    # Verify strong planted weights have exact sign recovery
    for idx in (1, 2, 5, 8):
        assert np.sign(surrogate.w_map[idx]) == np.sign(w_true[idx])
    # Verify posterior variances shrank below prior variance 2.0
    assert np.all(np.diag(surrogate.cov) < 2.0)

    # Verify gradient at MAP is below tolerance
    p_fit = surrogate.predict_proba(X_train)
    grad = X_train.T @ (p_fit - y_train) + 0.5 * surrogate.w_map
    assert float(np.linalg.norm(grad)) < 1e-6


def test_thompson_sampling_and_state_roundtrip() -> None:
    """Thompson samples are finite, distinct, and State serialization preserves posterior."""
    rng = np.random.default_rng(7)
    obs = [
        SurrogateObservation(
            round_num=1,
            persona="sports_fan",
            word_id=f"{i}A",
            features=[1.0 if j == 0 else float((i + j) % 2) for j in range(10)],
            solved=1 if i % 2 == 0 else 0,
        )
        for i in range(12)
    ]
    surrogate = BayesianLogisticSurrogate().fit_observations(obs)
    s1 = surrogate.sample_weights(rng)
    s2 = surrogate.sample_weights(rng)
    assert s1.shape == (10,)
    assert not np.allclose(s1, s2)

    names, mean, cov = surrogate.to_state_fields()
    state = CreatorState(
        version=1,
        feature_names=names,
        weight_mean=mean,
        weight_cov=cov,
        observations=obs,
    )
    restored = BayesianLogisticSurrogate.from_state(state)
    assert np.allclose(restored.w_map, surrogate.w_map)
    assert np.allclose(restored.cov, surrogate.cov)
