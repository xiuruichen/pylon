"""Statistical tests for comparing forecasts: pairwise (Diebold-Mariano), many models against one benchmark (White's reality check and
Hansen's Superior Predictive Ability), multiple-testing control (Benjamini-Hochberg) and power for the live record.

Convention for loss arrays: lower is better. Comparing model k with a benchmark, the differential d = loss_benchmark - loss_k is positive when
the model is better; the SPA null is "no model beats the benchmark" (E[d_k] <= 0 for every k).

References: Diebold and Mariano (1995); Harvey, Leybourne and Newbold (1997) small-sample correction; White (2000); Hansen (2005);
Politis and Romano (1994) stationary bootstrap; Benjamini and Hochberg (1995).
"""
import numpy as np
from scipy.stats import norm, t as student_t


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray, h: int = 1) -> dict:
    """Diebold-Mariano test of equal expected loss (two-sided), with the Harvey-Leybourne-Newbold correction and t reference distribution.
    h = forecast horizon (1 for one game or week ahead; the long-run variance uses a Bartlett kernel up to lag h-1)."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n = d.size
    dbar = d.mean()
    dc = d - dbar
    lrv = float(np.mean(dc * dc))
    for k in range(1, h):
        lrv += 2 * (1 - k / h) * float(np.mean(dc[k:] * dc[:-k]))
    if lrv <= 0:
        return {"mean_diff": float(dbar), "stat": float("nan"), "p": float("nan"), "n": n}
    stat = dbar / np.sqrt(lrv / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return {"mean_diff": float(dbar), "stat": float(stat), "p": float(2 * (1 - student_t.cdf(abs(stat), n - 1))), "n": n}


def stationary_bootstrap_indices(n: int, n_boot: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap: geometric block lengths with the given mean (mean_block = 1 is the ordinary i.i.d. bootstrap)."""
    idx = np.empty((n_boot, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, size=n_boot)
    restart = rng.random((n_boot, n)) < 1.0 / mean_block
    fresh = rng.integers(0, n, size=(n_boot, n))
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], fresh[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def spa_test(losses: dict[str, np.ndarray], benchmark: str, n_boot: int = 2000, mean_block: float = 3.0, seed: int = 0) -> dict:
    """Hansen's SPA test (with White's reality check as the upper p-value). Returns the three p-values: lower <= consistent <= upper (RC).
    A small consistent p-value is evidence that at least one model beats the benchmark; a large one says the best-looking model may be luck."""
    names = [k for k in losses if k != benchmark]
    b = np.asarray(losses[benchmark], float)
    D = np.stack([b - np.asarray(losses[k], float) for k in names])        # positive = model better than benchmark
    K, n = D.shape
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_indices(n, n_boot, mean_block, rng)
    dbar = D.mean(1)
    dstar = np.stack([D[k][idx].mean(1) for k in range(K)])                # (K, B)
    omega = np.sqrt(n) * dstar.std(1, ddof=1)
    omega = np.where(omega <= 1e-12, 1e-12, omega)
    tk = np.sqrt(n) * dbar / omega
    T = max(0.0, float(tk.max()))
    out = {"statistic": T, "best_model": names[int(np.argmax(tk))], "benchmark": benchmark, "n": n,
           "mean_diff": {k: float(v) for k, v in zip(names, dbar)}, "t_stat": {k: float(v) for k, v in zip(names, tk)}}
    recentre = {"lower": np.maximum(dbar, 0.0),
                "consistent": np.where(tk >= -np.sqrt(2 * np.log(np.log(max(n, 3)))), dbar, 0.0),
                "upper": dbar}
    for label, g in recentre.items():
        z = np.sqrt(n) * (dstar - g[:, None]) / omega[:, None]
        tb = np.maximum(0.0, z.max(0))
        out[f"p_{label}"] = float(np.mean(tb >= T))      # ">=" so that an observed statistic of exactly 0 (every model worse) gives p = 1
    return out


def benjamini_hochberg(p: np.ndarray, q: float = 0.05) -> dict:
    """BH step-up: adjusted p-values (q-values, in the original order) and the rejection mask at false-discovery rate q."""
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    prev = 1.0
    for rank in range(m, 0, -1):
        i = order[rank - 1]
        prev = min(prev, p[i] * m / rank)
        adj[i] = prev
    return {"adjusted": adj, "reject": adj <= q}


def min_detectable_effect(n: int, sd: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Smallest true mean paired difference detectable with the given power by a two-sided test on n paired observations with per-observation sd."""
    return float((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd / np.sqrt(n))


def n_required(effect: float, sd: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Paired observations needed to detect `effect` with the given power."""
    return int(np.ceil(((norm.ppf(1 - alpha / 2) + norm.ppf(power)) * sd / effect) ** 2))
