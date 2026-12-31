"""Pure NumPy Bayesian logistic regression surrogate (MAP + Laplace + Thompson)."""

from __future__ import annotations

import numpy as np

from xword.creator.features import FEATURE_NAMES
from xword.models import CreatorState, SurrogateObservation


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


class BayesianLogisticSurrogate:
    """Isotropic-Gaussian-prior Bayesian logistic regression with Laplace covariance."""

    def __init__(
        self,
        n_features: int = len(FEATURE_NAMES),
        prior_variance: float = 2.0,
        tol: float = 1e-6,
        max_iter: int = 100,
    ) -> None:
        self.n_features = n_features
        self.prior_variance = float(prior_variance)
        self.prior_precision = 1.0 / self.prior_variance
        self.tol = tol
        self.max_iter = max_iter
        self.w_map = np.zeros(n_features, dtype=np.float64)
        self.cov = self.prior_variance * np.eye(n_features, dtype=np.float64)

    def _neg_log_posterior(self, w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
        logits = X @ w
        # log(1 + exp(logits)) computed stably via logaddexp
        log_lik = np.sum(y * logits - np.logaddexp(0.0, logits))
        prior_pen = 0.5 * self.prior_precision * float(w @ w)
        return float(-log_lik + prior_pen)

    def fit(self, X: np.ndarray, y: np.ndarray) -> BayesianLogisticSurrogate:
        """Fit w_map via damped Newton-Raphson (IRLS) and compute Laplace Sigma."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)

        if X_arr.size == 0:
            self.w_map = np.zeros(self.n_features, dtype=np.float64)
            self.cov = self.prior_variance * np.eye(self.n_features, dtype=np.float64)
            return self

        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features:
            raise ValueError(
                f"Expected X shape (n, {self.n_features}), got {X_arr.shape}"
            )
        if y_arr.shape != (X_arr.shape[0],):
            raise ValueError(f"Expected y shape ({X_arr.shape[0]},), got {y_arr.shape}")

        w = np.zeros(self.n_features, dtype=np.float64)
        eye = np.eye(self.n_features, dtype=np.float64)

        for _ in range(self.max_iter):
            p = sigmoid(X_arr @ w)
            grad = X_arr.T @ (p - y_arr) + self.prior_precision * w
            if float(np.linalg.norm(grad)) < self.tol:
                break

            weights = np.clip(p * (1.0 - p), 1e-9, 0.25)
            hess = (X_arr.T * weights) @ X_arr + self.prior_precision * eye
            step = -np.linalg.solve(hess, grad)

            # Backtracking Armijo line search
            obj_curr = self._neg_log_posterior(w, X_arr, y_arr)
            slope = float(grad @ step)
            alpha = 1.0
            while alpha > 1e-6:
                w_cand = w + alpha * step
                if self._neg_log_posterior(w_cand, X_arr, y_arr) <= obj_curr + 1e-4 * alpha * slope:
                    break
                alpha *= 0.5
            w = w + alpha * step

        p_final = sigmoid(X_arr @ w)
        weights_final = np.clip(p_final * (1.0 - p_final), 1e-9, 0.25)
        hess_final = (X_arr.T * weights_final) @ X_arr + self.prior_precision * eye
        cov = np.linalg.inv(hess_final)
        self.w_map = w
        self.cov = 0.5 * (cov + cov.T)
        return self

    def fit_observations(
        self, observations: list[SurrogateObservation]
    ) -> BayesianLogisticSurrogate:
        """Fit directly from cumulative SurrogateObservation records."""
        if not observations:
            return self.fit(np.empty((0, self.n_features)), np.empty((0,)))
        X = np.array([obs.features for obs in observations], dtype=np.float64)
        y = np.array([obs.solved for obs in observations], dtype=np.float64)
        return self.fit(X, y)

    def predict_proba(
        self, X: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """Predict P(solve | X, weights) using w_map by default."""
        w = self.w_map if weights is None else np.asarray(weights, dtype=np.float64)
        return sigmoid(np.asarray(X, dtype=np.float64) @ w)

    def sample_weights(self, rng: np.random.Generator) -> np.ndarray:
        """Draw one Thompson-sampled weight vector from N(w_map, cov)."""
        jitter = 1e-10 * np.eye(self.n_features, dtype=np.float64)
        L = np.linalg.cholesky(self.cov + jitter)
        return self.w_map + L @ rng.standard_normal(self.n_features)

    @classmethod
    def from_state(
        cls,
        state: CreatorState,
        prior_variance: float = 2.0,
        tol: float = 1e-6,
        max_iter: int = 100,
    ) -> BayesianLogisticSurrogate:
        """Restore surrogate from CreatorState (refitting cleanly if observations exist)."""
        surrogate = cls(
            n_features=len(FEATURE_NAMES),
            prior_variance=prior_variance,
            tol=tol,
            max_iter=max_iter,
        )
        if state.weight_mean and state.weight_cov:
            surrogate.w_map = np.array(state.weight_mean, dtype=np.float64)
            surrogate.cov = np.array(state.weight_cov, dtype=np.float64)
        elif state.observations:
            surrogate.fit_observations(state.observations)
        return surrogate

    def to_state_fields(self) -> tuple[list[str], list[float], list[list[float]]]:
        """Serialize feature names, posterior mean, and covariance for CreatorState."""
        return (
            list(FEATURE_NAMES),
            [float(x) for x in self.w_map],
            [[float(v) for v in row] for row in self.cov],
        )


def brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Compute mean squared probability error (Brier score)."""
    y_arr = np.asarray(y_true, dtype=np.float64)
    p_arr = np.asarray(p_pred, dtype=np.float64)
    if y_arr.size == 0:
        return 0.0
    return float(np.mean((p_arr - y_arr) ** 2))
