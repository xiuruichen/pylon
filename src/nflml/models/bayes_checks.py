"""Bayesian workflow checks for the dynamic rating model: prior predictive, simulation-based calibration (Talts et al. 2018) of the filtered ratings and of the
Laplace hyperparameter fit.

The generative model is exactly what the filter assumes, including the sum-to-zero recentring applied to the true state after every week, so a correct filter gives
standardized prediction errors z = (true state - predicted state) / predicted sd with mean 0 and sd 1.
"""
import numpy as np
import polars as pl

from nflml.models import bayes_ratings as br

TRUE_HP = dict(sigma=4.0, q_o=0.3, q_d=0.3, tau_o=1.0, tau_d=1.0, rho=0.6, q_mu=0.1, h=2.0)


def small_schedule(n_teams: int = 8, seasons: int = 3, weeks: int = 14, seed: int = 0) -> br.Panel:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(2020, 2020 + seasons):
        for w in range(1, weeks + 1):
            perm = rng.permutation(n_teams)
            for k in range(n_teams // 2):
                rows.append((s, w, f"{s}_{w}_{k}", f"T{perm[2 * k]}", f"T{perm[2 * k + 1]}", 0.0, 0.0))
    return br.build_panel(pl.DataFrame(rows, schema=["season", "week", "game_id", "home_team", "away_team", "y_home", "y_away"], orient="row"))


def simulate(hp: dict, panel: br.Panel, rng: np.random.Generator):
    """Draw ratings and results from the model on this schedule. Returns the panel with simulated y and the true pre-game states (T, n)."""
    N = len(panel.teams)
    n = 1 + 2 * N
    x = np.zeros(n)
    x[0] = br.MU0
    P0 = np.diag(np.concatenate([[br.MU0_SD ** 2], np.full(2 * N, br.RATING_SD0 ** 2)]))
    x0, P0 = (np.asarray(a) for a in br._recentre(x, P0, N))
    L0 = np.linalg.cholesky(P0 + 1e-9 * np.eye(n))
    x = x0 + L0 @ rng.normal(size=n)
    y = np.zeros_like(panel.y)
    pre = np.zeros((len(panel.keys), n))
    for t in range(len(panel.keys)):
        new = panel.new_season[t] > 0
        rho = hp["rho"] if new else 1.0
        sd_o, sd_d = (hp["tau_o"], hp["tau_d"]) if new else (hp["q_o"], hp["q_d"])
        f = np.concatenate([[1.0], np.full(2 * N, rho)])
        q = np.concatenate([[hp["q_mu"]], np.full(N, sd_o), np.full(N, sd_d)])
        x = f * x + q * rng.normal(size=n)
        pre[t] = x
        for c in np.flatnonzero(panel.pm[t] > 0):
            y[t, c] = x[0] + x[1 + panel.off[t, c]] + x[1 + N + panel.dfn[t, c]] + hp["h"] * panel.home[t, c] + hp["sigma"] / np.sqrt(panel.w[t, c]) * rng.normal()
        x = np.asarray(br._recentre(x, np.eye(n), N)[0])
    p = br.Panel(**{**panel.__dict__, "y": y})
    return p, pre


def sbc_latent(n_rep: int = 40, hp: dict | None = None, seed: int = 0) -> dict:
    """Standardized one-step state prediction errors over simulated leagues. Pooled over the rating components of all steps after the first season."""
    hp = hp or TRUE_HP
    rng = np.random.default_rng(seed)
    base = small_schedule(seed=seed)
    N = len(base.teams)
    zs = []
    for _ in range(n_rep):
        p, pre = simulate(hp, base, rng)
        _, outs = br.run_filter({k: br.jnp.asarray(v) for k, v in hp.items()}, p, collect=True)
        x_pre, var = np.asarray(outs[3]), np.asarray(outs[4])
        z = (pre - x_pre) / np.sqrt(var)
        # skip step 0 (the prior itself) and drop mu, which the recentring ties to the rating means
        zs.append(z[1:, 1:])
    z = np.concatenate([a.ravel() for a in zs])
    return {"n": int(z.size), "mean": float(z.mean()), "sd": float(z.std()), "coverage90": float((np.abs(z) < 1.645).mean()), "coverage50": float((np.abs(z) < 0.6745).mean())}


def sbc_hyper(n_rep: int = 40, seed: int = 0, n_draws: int = 200) -> dict:
    """Rank of the true unconstrained hyperparameters within the Laplace draws, over simulated leagues from the PRIORS. A uniform rank histogram is calibrated."""
    rng = np.random.default_rng(seed)
    base = small_schedule(n_teams=12, seasons=6, weeks=14, seed=seed)
    ranks = {k: [] for k in br.NAMES}
    for r in range(n_rep):
        hp = {k: abs(rng.normal(0, br.PRIORS[k][1])) for k in br.POS}
        hp = {k: max(v, 0.05) for k, v in hp.items()}
        hp["sigma"] = max(hp["sigma"], 2.0)
        hp["rho"] = float(rng.beta(8, 2))
        hp["h"] = float(rng.normal(2, 2))
        p, _ = simulate(hp, base, rng)
        d = br.fit_laplace(p, n_draws=n_draws, seed=r)
        truth = {k: np.log(hp[k]) for k in br.POS} | {"rho": np.log(hp["rho"] / (1 - hp["rho"])), "h": hp["h"]}
        draws_u = {k: np.log(d[k]) for k in br.POS} | {"rho": np.log(d["rho"] / (1 - d["rho"])), "h": d["h"]}
        for k in br.NAMES:
            ranks[k].append(float((draws_u[k] < truth[k]).mean()))
    out = {}
    for k, v in ranks.items():
        v = np.asarray(v)
        from scipy.stats import kstest
        out[k] = {"mean_rank": float(v.mean()), "ks_p": float(kstest(v, "uniform").pvalue), "ranks": v.round(3).tolist()}
    return out


def prior_predictive(n: int = 200, seed: int = 0) -> dict:
    """Points per team-game implied by the priors on a league-sized schedule. The priors are deliberately weak: the central range is plausible (median about 23) but the
    tails are wider than football allows (about 8 percent negative values, 99.9th percentile above 100). The fitted hyperparameters lie well inside the priors."""
    rng = np.random.default_rng(seed)
    base = small_schedule(n_teams=32, seasons=2, weeks=17, seed=seed)
    vals = []
    for _ in range(n):
        hp = {k: abs(rng.normal(0, br.PRIORS[k][1])) for k in br.POS} | {"rho": float(rng.beta(8, 2)), "h": float(rng.normal(2, 2))}
        p, _ = simulate(hp, base, rng)
        vals.append(p.y[p.pm > 0])
    v = np.concatenate(vals)
    q = np.quantile(v, [0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999])
    return {"quantiles": dict(zip(["0.1%", "1%", "10%", "50%", "90%", "99%", "99.9%"], q.round(1).tolist())), "share_negative": float((v < 0).mean()), "share_over_70": float((v > 70).mean())}
