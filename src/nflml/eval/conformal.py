"""Conformal prediction intervals: static split conformal, adaptive conformal inference (ACI) for data that drift over time, and conformalized
quantile regression (CQR).

ACI (Gibbs and Candes 2021) keeps long-run coverage near the target even when the error scale shifts (as league scoring did between 2023 and 2025),
by nudging the miscoverage level after each miss or hit. CQR (Romano, Patterson and Candes 2019) widens or narrows quantile-regression intervals by
a conformal margin so that they cover at the nominal rate on exchangeable data.
"""
import numpy as np


def static_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile of nonconformity scores at miscoverage alpha (finite-sample corrected)."""
    s = np.sort(np.asarray(scores, float))
    n = s.size
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float("inf") if k > n else float(s[k - 1])


def static_intervals(y: np.ndarray, mu: np.ndarray, scale: np.ndarray, init_scores: np.ndarray, alpha: float) -> dict:
    """Intervals mu +/- q * scale with q fixed from the calibration scores |y - mu| / scale (the usual split-conformal baseline)."""
    q = static_quantile(init_scores, alpha)
    lo, hi = mu - q * scale, mu + q * scale
    cov = (y >= lo) & (y <= hi)
    return {"lo": lo, "hi": hi, "covered": cov, "coverage": float(cov.mean()), "mean_width": float(np.mean(hi - lo))}


def aci(y: np.ndarray, mu: np.ndarray, scale: np.ndarray, init_scores: np.ndarray, alpha: float = 0.2, gamma: float = 0.01) -> dict:
    """Adaptive conformal inference over a stream in time order. After each outcome: alpha_{t+1} = alpha_t + gamma * (alpha - miss_t).
    The interval at time t uses the (1 - alpha_t) quantile of all scores seen so far (calibration plus past outcomes)."""
    y, mu, scale = (np.asarray(a, float) for a in (y, mu, scale))
    past = list(np.asarray(init_scores, float))
    a_t = alpha
    lo, hi, trace, cov = (np.empty(y.size) for _ in range(4))
    for t in range(y.size):
        level = 1 - a_t
        if level >= 1:
            q = np.inf
        elif level <= 0:
            q = 0.0
        else:
            q = float(np.quantile(past, level))
        lo[t], hi[t], trace[t] = mu[t] - q * scale[t], mu[t] + q * scale[t], a_t
        miss = not (lo[t] <= y[t] <= hi[t])
        cov[t] = not miss
        a_t = a_t + gamma * (alpha - float(miss))
        past.append(abs(y[t] - mu[t]) / scale[t])
    finite = np.isfinite(hi - lo)
    return {"lo": lo, "hi": hi, "covered": cov.astype(bool), "coverage": float(cov.mean()), "alpha_trace": trace,
            "mean_width": float(np.mean((hi - lo)[finite])) if finite.any() else float("inf")}


def cqr_adjust(q_lo_cal: np.ndarray, q_hi_cal: np.ndarray, y_cal: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray, alpha: float) -> dict:
    """Conformalized quantile regression: widen (or narrow) predicted [q_lo, q_hi] by the conformal margin Q of the calibration conformity scores."""
    e = np.maximum(np.asarray(q_lo_cal) - np.asarray(y_cal), np.asarray(y_cal) - np.asarray(q_hi_cal))
    Q = static_quantile(e, alpha)
    return {"lo": np.asarray(q_lo) - Q, "hi": np.asarray(q_hi) + Q, "margin": Q}


def coverage_by_group(covered: np.ndarray, groups: np.ndarray) -> dict:
    """Empirical coverage per group label (for example per season), to see drift and under- or over-coverage."""
    covered, groups = np.asarray(covered, float), np.asarray(groups)
    return {str(g): float(covered[groups == g].mean()) for g in np.unique(groups)}
