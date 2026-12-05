"""Stage 1: team game-script simulator anchored to Vegas lines.

Per game: (home_pts, away_pts) from a Gaussian copula over negative-binomial marginals whose mean is
alpha * Vegas implied points; then each team's plays and dropback share are conditioned on the
SIMULATED margin and total, which is the source of game-script correlation downstream.
"""
from dataclasses import dataclass, field

import numpy as np
import polars as pl
from scipy.stats import nbinom, norm

PLAY_X = ["plays_prior", "opp_plays_prior", "margin"]
SHARE_X = ["share_prior", "opp_def_share_prior", "margin", "total_pts"]


@dataclass
class Stage1Params:
    alpha: float
    r_pts: float
    rho: float
    plays_coef: np.ndarray
    r_plays: float
    share_coef: np.ndarray
    tau_share: float
    td_table: dict[int, np.ndarray] = field(repr=False)


def _nb_r(resid: np.ndarray, mu: np.ndarray) -> float:
    excess = float(np.var(resid) - np.mean(mu))
    return float(np.mean(mu) ** 2 / excess) if excess > 1e-6 else 1e6


def _design(df: pl.DataFrame, cols: list[str], scale: dict[str, float]) -> np.ndarray:
    X = [np.ones(df.height)] + [df[c].to_numpy() / scale.get(c, 1.0) for c in cols]
    return np.column_stack(X)


SCALE = {"margin": 10.0, "total_pts": 10.0}


def fit_stage1(train: pl.DataFrame) -> Stage1Params:
    t = train.drop_nulls(["pts", "implied_pts", "plays", "dropbacks"])
    alpha = float(t["pts"].mean() / t["implied_pts"].mean())
    mu = alpha * t["implied_pts"].to_numpy()
    r_pts = _nb_r(t["pts"].to_numpy() - mu, mu)
    # copula correlation from randomized PITs of the two teams in each game
    rng = np.random.default_rng(0)
    p = r_pts / (r_pts + mu)
    y = t["pts"].to_numpy()
    lo, hi = nbinom.cdf(y - 1, r_pts, p), nbinom.cdf(y, r_pts, p)
    z = norm.ppf(np.clip(lo + rng.uniform(size=y.shape) * (hi - lo), 1e-6, 1 - 1e-6))
    g = t.with_columns(pl.Series("z", z)).select("season", "week", "team", "opp", "z")
    pair = g.join(g.rename({"team": "opp", "opp": "team", "z": "z_opp"}), on=["season", "week", "team", "opp"])
    rho = float(np.corrcoef(pair["z"].to_numpy(), pair["z_opp"].to_numpy())[0, 1])

    t = t.with_columns((pl.col("pts") + pl.col("opp_pts")).alias("total_pts"))
    Xp = _design(t, PLAY_X, SCALE)
    yp = t["plays"].to_numpy().astype(float)
    cp = np.linalg.lstsq(Xp, yp, rcond=None)[0]
    mu_p = Xp @ cp
    r_plays = _nb_r(yp - mu_p, mu_p)

    sh = t["share"].to_numpy().clip(0.05, 0.95)
    Xs = _design(t, SHARE_X, SCALE)
    ys = np.log(sh / (1 - sh))
    cs = np.linalg.lstsq(Xs, ys, rcond=None)[0]
    resid = ys - Xs @ cs
    pp = 1 / (1 + np.exp(-(Xs @ cs)))
    binom_var = 1 / (yp * pp * (1 - pp))
    tau = float(np.sqrt(max(np.mean(resid**2 - binom_var), 1e-4)))

    tds = {int(k): np.array(v) for k, v in t.group_by("pts").agg(pl.col("tds")).iter_rows()}
    return Stage1Params(alpha, r_pts, rho, cp, r_plays, cs, tau, tds)


def _sample_tds(pts: np.ndarray, table: dict[int, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    out = np.zeros(pts.shape, dtype=np.int16)
    flat, o = pts.ravel(), out.ravel()
    keys = np.array(sorted(table))
    for k in np.unique(flat):
        idx = flat == k
        src = table[int(k)] if int(k) in table else table[int(keys[np.abs(keys - k).argmin()])]
        o[idx] = rng.choice(src, size=idx.sum())
    return out


def simulate_games(params: Stage1Params, games: pl.DataFrame, n_sims: int, rng: np.random.Generator) -> dict:
    """games: one row per game with h_*/a_* columns. Returns arrays shaped (n_sims, n_games)."""
    n = games.height
    z = rng.standard_normal((n_sims, n, 2))
    z1, z2 = z[..., 0], params.rho * z[..., 0] + np.sqrt(1 - params.rho**2) * z[..., 1]
    out = {}
    pts = {}
    for side, zz in (("h", z1), ("a", z2)):
        mu = params.alpha * games[f"{side}_implied_pts"].to_numpy()[None, :]
        pts[side] = nbinom.ppf(norm.cdf(zz), params.r_pts, params.r_pts / (params.r_pts + mu))
    total = pts["h"] + pts["a"]
    for side, other, sign in (("h", "a", 1.0), ("a", "h", -1.0)):
        margin = sign * (pts["h"] - pts["a"])
        g = lambda c: games[c].to_numpy()[None, :]
        feats = {"plays_prior": g(f"{side}_plays_prior"), "opp_plays_prior": g(f"{other}_plays_prior"),
                 "margin": margin, "share_prior": g(f"{side}_share_prior"),
                 "opp_def_share_prior": g(f"{other}_def_share_prior"), "total_pts": total}
        cp = params.plays_coef
        mu_p = cp[0] + sum(cp[i + 1] * feats[c] / SCALE.get(c, 1.0) for i, c in enumerate(PLAY_X))
        mu_p = np.clip(mu_p, 35, None)
        plays = nbinom.ppf(rng.uniform(size=mu_p.shape), params.r_plays, params.r_plays / (params.r_plays + mu_p))
        cs = params.share_coef
        logit = cs[0] + sum(cs[i + 1] * feats[c] / SCALE.get(c, 1.0) for i, c in enumerate(SHARE_X))
        p = 1 / (1 + np.exp(-(logit + params.tau_share * rng.standard_normal(logit.shape))))
        dropbacks = rng.binomial(plays.astype(int), p)
        out[side] = {"pts": pts[side], "plays": plays, "dropbacks": dropbacks,
                     "tds": _sample_tds(pts[side].astype(int), params.td_table, rng)}
    return out


def games_wide(team_games: pl.DataFrame) -> pl.DataFrame:
    """One row per game with h_/a_ prefixed columns, from the long team-game table."""
    cols = ["pts", "plays", "dropbacks", "tds", "implied_pts", "plays_prior", "share_prior", "def_share_prior"]
    h = team_games.filter(pl.col("is_home")).select(
        "season", "week", "team", "opp", "spread", "total_line", *[pl.col(c).alias(f"h_{c}") for c in cols])
    a = team_games.filter(~pl.col("is_home")).select(
        pl.col("season"), pl.col("week"), pl.col("opp").alias("team"),
        *[pl.col(c).alias(f"a_{c}") for c in cols])
    return h.join(a, on=["season", "week", "team"]).rename({"team": "home", "opp": "away"})
