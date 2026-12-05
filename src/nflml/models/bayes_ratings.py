"""Dynamic Bayesian team ratings: a linear-Gaussian state-space model fitted with a Kalman filter, hyperparameters from a Laplace approximation (L-BFGS MAP plus Hessian; NUTS via NumPyro is available as a slow reference but is not used in the walk-forward).

For one scoring component (points, EPA per pass...), the observation of team i's offense in a game against team j is

    y = mu + h * home + o_i + d_j + noise,    noise variance = sigma^2 / w

with league level mu, home edge h, offense ratings o and defense ratings d (d > 0 means the defense allows more). Ratings follow random walks by week; at each
new season they shrink by rho and add extra variance tau^2 (roster turnover). The sum-to-zero constraint on o and on d is an exact reparameterization applied after
every update (the mean moves into mu), so the predicted observations never change.

Point-in-time by construction: a game's prediction is the state AFTER the time update and BEFORE that week's measurement update (the filter, never the smoother).
Hyperparameters for an evaluation season come from seasons before it only. Hyperparameters are Bayesian (Laplace draws); the ratings given the hyperparameters are
exact Gaussian posteriors. This is a hierarchical Bayesian model, with the latent ratings marginalized analytically instead of sampled.

Requires the optional `ml` extra (jax, numpyro).
"""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import polars as pl

jax.config.update("jax_enable_x64", True)

K = 32                       # observation slots per week: at most 16 games, two team offenses each (home in 2k, away in 2k+1)
MU0, MU0_SD, RATING_SD0 = 22.0, 5.0, 3.0


@dataclass
class Panel:
    """Week-by-week observation arrays. Slot 2k is game k's home offense, slot 2k+1 its away offense."""
    teams: list
    keys: list                 # (season, week) per step
    new_season: np.ndarray     # (T,) 1.0 at the first step of a season
    off: np.ndarray            # (T,K) offense team index
    dfn: np.ndarray            # (T,K) opposing team index
    home: np.ndarray           # (T,K) 1.0 for the home team's offense
    y: np.ndarray              # (T,K) observed value (0 where unobserved)
    w: np.ndarray              # (T,K) precision weight (observation variance = sigma^2 / w)
    pm: np.ndarray             # (T,K) slot holds a scheduled game (prediction wanted)
    om: np.ndarray             # (T,K) slot holds an observed result
    game_id: np.ndarray        # (T, K//2) object array of game ids ("" for empty)


def build_panel(games: pl.DataFrame, teams: list | None = None) -> Panel:
    """games: one row per game with season, week, game_id, home_team, away_team, y_home, y_away (null until played) and optional w_home, w_away."""
    g = games.sort("season", "week", "game_id")
    teams = teams or sorted(set(g["home_team"].to_list()) | set(g["away_team"].to_list()))
    ix = {t: i for i, t in enumerate(teams)}
    keys = sorted(set(zip(g["season"].to_list(), g["week"].to_list())))
    kix = {k: i for i, k in enumerate(keys)}
    T = len(keys)
    z = lambda: np.zeros((T, K))
    off, dfn, home, y, w, pm, om = z().astype(int), z().astype(int), z(), z(), np.ones((T, K)), z(), z()
    gid = np.full((T, K // 2), "", dtype=object)
    slot = [0] * T
    wh = g["w_home"].to_list() if "w_home" in g.columns else [1.0] * g.height
    wa = g["w_away"].to_list() if "w_away" in g.columns else [1.0] * g.height
    for r, (s, wk, game, h, a, yh, ya) in enumerate(zip(g["season"], g["week"], g["game_id"], g["home_team"], g["away_team"], g["y_home"], g["y_away"])):
        t = kix[(s, wk)]
        k = slot[t]
        if k >= K // 2:
            raise ValueError(f"more than {K // 2} games in season {s} week {wk}")
        slot[t] += 1
        gid[t, k] = game
        for j, (tm, op, hm, val, wt) in enumerate(((h, a, 1.0, yh, wh[r]), (a, h, 0.0, ya, wa[r]))):
            c = 2 * k + j
            off[t, c], dfn[t, c], home[t, c], pm[t, c], w[t, c] = ix[tm], ix[op], hm, 1.0, wt
            if val is not None:
                y[t, c], om[t, c] = val, 1.0
    seasons = [k[0] for k in keys]
    new_season = np.array([1.0 if i == 0 or seasons[i] != seasons[i - 1] else 0.0 for i in range(T)])
    return Panel(teams, keys, new_season, off, dfn, home, y, w, pm, om, gid)


def _hx(x, off, dfn, mask, N):
    """H x for the design matrix whose row k has ones at mu, o[off[k]] and d[dfn[k]] (rows with mask 0 are zero), by gathers."""
    return (x[0] + x[1 + off] + x[1 + N + dfn]) * mask


def _hp(P, off, dfn, mask, N):
    """H P (K x n) by gathers instead of a dense product."""
    return (P[0][None, :] + P[1 + off, :] + P[1 + N + dfn, :]) * mask[:, None]


def _hph(HP, off, dfn, mask, N):
    """H P H' (K x K) from H P."""
    return (HP[:, :1] + jnp.take(HP, 1 + off, axis=1) + jnp.take(HP, 1 + N + dfn, axis=1)) * mask[None, :]


def _recentre(x, P, N):
    """Exact map o -> o - mean(o), d -> d - mean(d), mu -> mu + mean(o) + mean(d), applied without forming the n x n matrix."""
    def tx(v):
        mo, md = v[1:1 + N].mean(0), v[1 + N:].mean(0)
        return jnp.concatenate([(v[0] + mo + md)[None], v[1:1 + N] - mo, v[1 + N:] - md], axis=0)

    return tx(x), tx(tx(P).T).T


def run_filter(hp: dict, panel: Panel, collect: bool = False):
    """hp: sigma, q_o, q_d, tau_o, tau_d, rho, q_mu, h (scalars). Returns the total log likelihood (and per-step outputs if collect)."""
    N = len(panel.teams)
    n = 1 + 2 * N
    arrs = tuple(jnp.asarray(a) for a in (panel.off, panel.dfn, panel.home, panel.y, panel.w, panel.pm, panel.om, panel.new_season))
    x0 = jnp.zeros(n).at[0].set(MU0)
    P0 = jnp.diag(jnp.concatenate([jnp.array([MU0_SD ** 2]), jnp.full(2 * N, RATING_SD0 ** 2)]))
    x0, P0 = _recentre(x0, P0, N)

    def step(carry, inp):
        x, P = carry
        off, dfn, home, y, w, pm, om, new = inp
        rho = jnp.where(new > 0, hp["rho"], 1.0)
        f = jnp.concatenate([jnp.ones(1), jnp.full(N, rho), jnp.full(N, rho)])
        qo = jnp.where(new > 0, hp["tau_o"], hp["q_o"]) ** 2
        qd = jnp.where(new > 0, hp["tau_d"], hp["q_d"]) ** 2
        q = jnp.concatenate([jnp.array([hp["q_mu"] ** 2]), jnp.full(N, qo), jnp.full(N, qd)])
        x = f * x
        P = f[:, None] * P * f[None, :] + jnp.diag(q)
        # measurement update with the observed slots only
        HP = _hp(P, off, dfn, om, N)
        R = jnp.diag(jnp.where(om > 0, hp["sigma"] ** 2 / w, 1.0))
        S = _hph(HP, off, dfn, om, N) + R
        L = jnp.linalg.cholesky(S)
        r = (y - hp["h"] * home - _hx(x, off, dfn, om, N)) * om
        a = jax.scipy.linalg.solve_triangular(L, r, lower=True)
        ll = -0.5 * a @ a - jnp.sum(jnp.log(jnp.diag(L))) - 0.5 * jnp.sum(om) * jnp.log(2 * jnp.pi)
        SiHP = jax.scipy.linalg.cho_solve((L, True), HP)                  # S^-1 H P
        x_new = x + HP.T @ jax.scipy.linalg.cho_solve((L, True), r)
        P_new = P - HP.T @ SiHP                                            # P - P H' S^-1 H P (x64 keeps this positive definite)
        P_new = 0.5 * (P_new + P_new.T)
        x_new, P_new = _recentre(x_new, P_new, N)
        if not collect:
            return (x_new, P_new), (ll,)
        # pre-game prediction for every scheduled game: the state after the time update, before this week's results
        HPp = _hp(P, off, dfn, pm, N)
        Rp = jnp.diag(jnp.where(pm > 0, hp["sigma"] ** 2 / w, 1.0))
        mean_pre = (_hx(x, off, dfn, pm, N) + hp["h"] * home) * pm
        return (x_new, P_new), (ll, mean_pre, _hph(HPp, off, dfn, pm, N) + Rp, x, jnp.diag(P))

    _, outs = jax.lax.scan(step, (x0, P0), arrs)
    return (jnp.sum(outs[0]), outs) if collect else jnp.sum(outs[0])


PRIORS = dict(sigma=("hn", 15.0), q_o=("hn", 0.7), q_d=("hn", 0.7), tau_o=("hn", 2.5), tau_d=("hn", 2.5), q_mu=("hn", 0.4))


def numpyro_model(panel: Panel):
    import numpyro
    import numpyro.distributions as dist

    hp = {k: numpyro.sample(k, dist.HalfNormal(v[1])) for k, v in PRIORS.items()}
    hp["rho"] = numpyro.sample("rho", dist.Beta(8.0, 2.0))
    hp["h"] = numpyro.sample("h", dist.Normal(2.0, 2.0))
    numpyro.factor("loglik", run_filter(hp, panel))


POS = list(PRIORS)                      # positive hyperparameters, sampled on the log scale
NAMES = POS + ["rho", "h"]              # rho on the logit scale, h as is


def _unpack(u):
    hp = {k: jnp.exp(u[i]) for i, k in enumerate(POS)}
    hp["rho"] = jax.nn.sigmoid(u[len(POS)])
    hp["h"] = u[len(POS) + 1]
    return hp


VARIANTS = ("dynamic", "static", "reset")


def apply_variant(hp: dict, variant: str) -> dict:
    """dynamic: as fitted. static: ratings never move (no weekly or season innovation, no shrinkage). reset: every season starts from a fresh diffuse prior
    (no carry-over, rho = 0) and moves weekly within it. Parameters a variant ignores keep their priors and do not affect the likelihood."""
    if variant == "dynamic":
        return hp
    tiny = jnp.asarray(1e-4)
    if variant == "static":
        return {**hp, "q_o": tiny, "q_d": tiny, "tau_o": tiny, "tau_d": tiny, "rho": jnp.asarray(1.0)}
    if variant == "reset":
        return {**hp, "rho": jnp.asarray(0.0)}
    raise ValueError(variant)


def log_posterior(u, panel: Panel, variant: str = "dynamic"):
    """Log posterior of the hyperparameters on the unconstrained scale (priors and change-of-variable terms included)."""
    hp = _unpack(u)
    hp_run = apply_variant(hp, variant)
    lp = sum(-0.5 * (hp[k] / PRIORS[k][1]) ** 2 + u[i] for i, k in enumerate(POS))            # half-normal priors, Jacobian of exp
    rho = hp["rho"]
    lp = lp + 7.0 * jnp.log(rho) + jnp.log1p(-rho) + jnp.log(rho) + jnp.log1p(-rho)             # Beta(8, 2) prior, Jacobian of the logistic
    lp = lp - 0.5 * ((hp["h"] - 2.0) / 2.0) ** 2
    return lp + run_filter(hp_run, panel)


def fit_laplace(panel: Panel, n_draws: int = 200, seed: int = 0, start: dict | None = None, variant: str = "dynamic") -> dict:
    """Type-II MAP of the hyperparameters (L-BFGS) and a Gaussian (Laplace) approximation around it, returned as draws like `fit_hyper`.

    This is an approximation to the hyperparameter posterior (NUTS is the reference, see `fit_hyper`); the ratings given the hyperparameters stay exact."""
    from scipy.optimize import minimize

    obj = jax.jit(lambda u: -log_posterior(u, panel, variant))
    grad = jax.jit(jax.grad(lambda u: -log_posterior(u, panel, variant)))
    u0 = np.array([np.log(9.0), np.log(0.3), np.log(0.3), np.log(1.0), np.log(1.0), np.log(0.1), 1.0, 2.0]) if start is None else start["u"]
    res = minimize(lambda u: float(obj(jnp.asarray(u))), u0, jac=lambda u: np.asarray(grad(jnp.asarray(u))), method="L-BFGS-B", options={"maxiter": 200})
    u_hat = res.x
    H = np.asarray(jax.hessian(lambda u: -log_posterior(u, panel, variant))(jnp.asarray(u_hat)))
    w, V = np.linalg.eigh(0.5 * (H + H.T))
    ok = w.min() > 1e-6
    w = np.maximum(w, 1e-4)                                         # a flat direction (e.g. a variance at the boundary) gets a wide, not infinite, spread
    cov = V @ np.diag(1.0 / w) @ V.T
    rng = np.random.default_rng(seed)
    U = rng.multivariate_normal(u_hat, cov, size=n_draws)
    draws = {k: np.exp(U[:, i]) for i, k in enumerate(POS)}
    draws["rho"] = 1 / (1 + np.exp(-U[:, len(POS)]))
    draws["h"] = U[:, len(POS) + 1]
    draws["_diag"] = {"method": "laplace", "variant": variant, "converged": bool(res.success), "hessian_pd": bool(ok), "u": u_hat, "neg_log_post": float(res.fun), "iterations": int(res.nit)}
    return draws


def fit_hyper(panel: Panel, num_warmup: int = 400, num_samples: int = 400, chains: int = 1, seed: int = 0) -> dict:
    """NUTS draws of the hyperparameters given the panel (use only games already played before the evaluation season). Slow: the reference fit."""
    from numpyro.infer import MCMC, NUTS

    mcmc = MCMC(NUTS(numpyro_model, target_accept_prob=0.9), num_warmup=num_warmup, num_samples=num_samples, num_chains=chains, progress_bar=False)
    mcmc.run(jax.random.PRNGKey(seed), panel=panel)
    draws = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    draws["_diag"] = {"divergences": int(mcmc.get_extra_fields()["diverging"].sum())}
    return draws


def predict(panel: Panel, draws: dict, n_draws: int = 40, seed: int = 0, variant: str = "dynamic") -> dict:
    """Pre-game predictions for every scheduled game, averaged over hyperparameter draws (mixture mean and variance).

    Returns arrays per game (flattened over weeks, in panel order): game_id, season, week, mu_home, mu_away, var_home, var_away, cov (home, away), plus
    the margin mean and variance, and the pre-game offense and defense ratings of every team per step.
    """
    names = [k for k in draws if not k.startswith("_")]
    idx = np.linspace(0, len(draws["sigma"]) - 1, min(n_draws, len(draws["sigma"]))).astype(int)
    f = jax.jit(lambda hp: run_filter(hp, panel, collect=True)[1])
    means, covs, ratings, pvars = [], [], [], []
    for i in idx:
        hp = apply_variant({k: jnp.asarray(draws[k][i]) for k in names}, variant)
        _, mean_pre, S_pre, x_pre, p_pre = f(hp)
        means.append(np.asarray(mean_pre)), covs.append(np.asarray(S_pre)), ratings.append(np.asarray(x_pre)), pvars.append(np.asarray(p_pre))
    means, covs, ratings, pvars = np.stack(means), np.stack(covs), np.stack(ratings), np.stack(pvars)  # (D,T,K), (D,T,K,K), (D,T,n), (D,T,n)
    r_mean = ratings.mean(0)
    r_var = pvars.mean(0) + ratings.var(0)                                           # law of total variance over hyperparameter draws
    m = means.mean(0)
    C = covs.mean(0) + np.einsum("dtk,dtl->tkl", means - m, means - m) / len(idx)  # law of total covariance
    rows = []
    for t, (s, wk) in enumerate(panel.keys):
        for k in range(K // 2):
            gid = panel.game_id[t, k]
            if gid == "":
                continue
            a, b = 2 * k, 2 * k + 1
            rows.append((gid, s, wk, m[t, a], m[t, b], C[t, a, a], C[t, b, b], C[t, a, b]))
    out = pl.DataFrame(rows, schema=["game_id", "season", "week", "mu_home", "mu_away", "var_home", "var_away", "cov_ha"], orient="row")
    out = out.with_columns((pl.col("mu_home") - pl.col("mu_away")).alias("mu_margin"), (pl.col("var_home") + pl.col("var_away") - 2 * pl.col("cov_ha")).alias("var_margin"),
                           (pl.col("mu_home") + pl.col("mu_away")).alias("mu_total"), (pl.col("var_home") + pl.col("var_away") + 2 * pl.col("cov_ha")).alias("var_total"))
    return {"games": out, "ratings": r_mean, "rating_var": r_var, "teams": panel.teams, "keys": panel.keys}


def points_panel(sched: pl.DataFrame | None = None) -> Panel:
    """Regular-season points of every game (null until played); unplayed scheduled games are predicted but not used."""
    from nflml.backtest.team_games import schedule_rows

    s = schedule_rows(sched)
    return build_panel(s.select("season", "week", "game_id", "home_team", "away_team", pl.col("home_score").alias("y_home"), pl.col("away_score").alias("y_away")))
