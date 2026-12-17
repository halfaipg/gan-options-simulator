"""
Vector autoregression VAR(p): the classical benchmark of Wiese et al. (2019).

    X[t+1] = A_1 X[t] + ... + A_p X[t-p+1] + b + Z[t+1],   Z ~ N(0, Sigma)
"""

import os

import numpy as np


class VARModel:
    """VAR(p) fitted by least squares, with the same generation interface as the GANs."""

    def __init__(self, order=2, seed=None):
        self.name = f'VAR({order})'
        self.order = self.state_length = order
        self.rng = np.random.default_rng(seed)
        self.coefficients = None  # (order * N + 1, N), most recent lag first, intercept last
        self.noise_cholesky = None

    def _regressors(self, states):
        """(n, order, N) states, oldest first -> (n, order * N + 1) design matrix."""
        lags = states[:, ::-1, :].reshape(len(states), -1)
        return np.concatenate([lags, np.ones((len(states), 1))], axis=1)

    def fit(self, windows):
        """
        Fit to windows of shape (n, order + 1, N): ``order`` past observations
        followed by the next one.
        """
        windows = np.asarray(windows, dtype=float)
        design, targets = self._regressors(windows[:, :-1]), windows[:, -1]
        self.coefficients = np.linalg.lstsq(design, targets, rcond=None)[0]
        residuals = targets - design @ self.coefficients
        covariance = residuals.T @ residuals / max(1, len(design) - design.shape[1])
        self.noise_cholesky = np.linalg.cholesky(covariance + 1e-12 * np.eye(covariance.shape[0]))
        return self

    def save(self, directory):
        """Save the fitted parameters, so that :meth:`load` can rebuild the model."""
        os.makedirs(directory, exist_ok=True)
        np.savez(os.path.join(directory, 'var.npz'), order=self.order, coefficients=self.coefficients,
                 noise_cholesky=self.noise_cholesky)

    @classmethod
    def load(cls, directory, seed=None):
        """Rebuild a model saved with :meth:`save`."""
        with np.load(os.path.join(directory, 'var.npz')) as data:
            model = cls(order=int(data['order']), seed=seed)
            model.coefficients, model.noise_cholesky = data['coefficients'], data['noise_cholesky']
        return model

    def generate_paths(self, n_paths, n_steps, initial_states=None):
        """
        Generate paths by recursive sampling from initial states of shape
        (n_paths, order, N). Returns (n_paths, n_steps, N).
        """
        if self.coefficients is None:
            raise ValueError("The model must be fitted before generating")
        state = np.array(initial_states, dtype=float)
        if state.ndim == 2:
            state = np.repeat(state[None], n_paths, axis=0)
        paths = np.empty((n_paths, n_steps, state.shape[-1]))
        for i in range(n_steps):
            noise = self.rng.standard_normal((n_paths, state.shape[-1])) @ self.noise_cholesky.T
            paths[:, i] = self._regressors(state) @ self.coefficients + noise
            state = np.concatenate([state[:, 1:], paths[:, i:i + 1]], axis=1)
        return paths
