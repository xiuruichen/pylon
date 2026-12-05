"""Multivariate proper scores. X: (n_sims, d) joint forecast sample, y: (d,) realized."""
import numpy as np


def energy_score(X: np.ndarray, y: np.ndarray, rng: np.random.Generator, n_max: int = 400) -> float:
    X = X[:n_max]
    Xp = X[rng.permutation(len(X))]
    return float(np.linalg.norm(X - y, axis=1).mean() - 0.5 * np.linalg.norm(X - Xp, axis=1).mean())


def variogram_score(X: np.ndarray, y: np.ndarray, p: float = 0.5) -> float:
    """Sensitive to dependence structure: compares |y_i - y_j|^p to its forecast expectation."""
    d = X.shape[1]
    iu, ju = np.triu_indices(d, 1)
    obs = np.abs(y[iu] - y[ju]) ** p
    exp = (np.abs(X[:, iu] - X[:, ju]) ** p).mean(0)
    return float(((obs - exp) ** 2).sum())
