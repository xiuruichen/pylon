"""Distributional scores for simulated outcomes. sims has shape (n_sims, n_obs)."""
import numpy as np


def crps_empirical(sims: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-observation CRPS = E|X-y| - 0.5 E|X-X'| using the sorted-sample identity."""
    n = sims.shape[0]
    term1 = np.abs(sims - y[None, :]).mean(0)
    xs = np.sort(sims, axis=0)
    w = (2 * np.arange(1, n + 1) - n - 1)[:, None]
    e_pair = 2.0 / n**2 * (w * xs).sum(0)
    return term1 - 0.5 * e_pair


def randomized_pit(sims: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    below = (sims < y[None, :]).mean(0)
    equal = (sims == y[None, :]).mean(0)
    return below + rng.uniform(size=y.shape) * equal


def coverage(pit: np.ndarray, level: float) -> float:
    """Share of observations inside the central `level` predictive interval (ideal = level)."""
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    return float(((pit >= lo) & (pit <= hi)).mean())
