"""Evaluation of the Bayesian rating filter: variant comparison by prequential log predictive density, posterior predictive checks, and the model-checking suite.

Everything here is on development seasons (2018 to 2024). Variant differences use a week-clustered bootstrap (games in one week share filter state, so they are not
independent) and the Diebold-Mariano test on week-summed differences, in time order.
"""
import functools
import json

import numpy as np
import polars as pl
from scipy.stats import norm

from nflml.backtest.bayes_games import bayes_points_predictor
from nflml.backtest.team_games import game_table
from nflml.config import settings
from nflml.eval.stat_tests import dm_test

SUBDIRS = {"dynamic": "bayes_pts", "static": "bayes_pts_static", "reset": "bayes_pts_reset"}


def _season_frame(variant: str, season: int, g: pl.DataFrame) -> pl.DataFrame:
    p = bayes_points_predictor(cache_dir=settings.data_dir / "runs" / SUBDIRS[variant], variant=variant)
    d = p.compute(season)["games"].filter(pl.col("season") == season)
    return d.join(g, on="game_id").drop_nulls("home_score")


def lpd_frame(variant: str, seasons: list[int], g: pl.DataFrame) -> pl.DataFrame:
    """Per-game log density of (home points, away points) under the predictive bivariate normal."""
    out = []
    for s in seasons:
        d = _season_frame(variant, s, g)
        r0, r1 = (d["home_score"] - d["mu_home"]).to_numpy(), (d["away_score"] - d["mu_away"]).to_numpy()
        a, b, c = d["var_home"].to_numpy(), d["var_away"].to_numpy(), d["cov_ha"].to_numpy()
        det = a * b - c * c
        q = (b * r0 ** 2 - 2 * c * r0 * r1 + a * r1 ** 2) / det
        out.append(d.select("game_id", "season", "week").with_columns(pl.Series("lpd", -0.5 * q - 0.5 * np.log(det) - np.log(2 * np.pi))))
    return pl.concat(out)


def clustered_diff(a: pl.DataFrame, b: pl.DataFrame, n_boot: int = 4000, seed: int = 0) -> dict:
    """Mean per-game LPD difference a minus b, week-clustered bootstrap CI, and DM test on week sums in time order."""
    m = a.join(b, on="game_id", suffix="_b").with_columns((pl.col("lpd") - pl.col("lpd_b")).alias("d"))
    wk = m.group_by("season", "week").agg(pl.col("d").sum().alias("s"), pl.len().alias("n")).sort("season", "week")
    s, n = wk["s"].to_numpy(), wk["n"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (n_boot, len(s)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    dm = dm_test(s / n, np.zeros(len(s)))
    return {"mean_diff": float(s.sum() / n.sum()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], "dm_p": dm["p"], "n_games": int(n.sum()), "n_weeks": int(len(s))}


def posterior_predictive(variant: str, seasons: list[int], g: pl.DataFrame) -> dict:
    """Coverage of home and away points, margin calibration, blowout rate, and the model's own mass on negative points, all on played games."""
    rows = [_season_frame(variant, s, g) for s in seasons]
    d = pl.concat(rows)
    out = {}
    for side in ("home", "away"):
        z = ((d[f"{side}_score"] - d[f"mu_{side}"]) / d[f"var_{side}"].sqrt()).to_numpy()
        out[f"{side}_points"] = {"z_mean": float(z.mean()), "z_sd": float(z.std()), "cov50": float((np.abs(z) < 0.6745).mean()), "cov90": float((np.abs(z) < 1.645).mean()),
                                 "pred_mass_below_zero": float(norm.cdf(-d[f"mu_{side}"].to_numpy() / d[f"var_{side}"].sqrt().to_numpy()).mean())}
    mu, sd = d["mu_margin"].to_numpy(), d["var_margin"].sqrt().to_numpy()
    m = (d["home_score"] - d["away_score"]).to_numpy()
    zm = (m - mu) / sd
    out["margin"] = {"z_mean": float(zm.mean()), "z_sd": float(zm.std()), "cov50": float((np.abs(zm) < 0.6745).mean()), "cov90": float((np.abs(zm) < 1.645).mean())}
    out["blowout_over_21"] = {"actual": float((np.abs(m) > 21).mean()), "predicted": float((norm.cdf((-21 - mu) / sd) + 1 - norm.cdf((21 - mu) / sd)).mean())}
    out["n_games"] = int(d.height)
    return out


def run(seasons: list[int] | None = None, checks: bool = True) -> dict:
    seasons = seasons or list(range(2018, 2025))
    g = game_table().select("game_id", "home_score", "away_score")
    lpd = {v: lpd_frame(v, seasons, g) for v in SUBDIRS}
    out = {"seasons": seasons, "mean_lpd": {v: float(f["lpd"].mean()) for v, f in lpd.items()}}
    out["dynamic_minus"] = {v: clustered_diff(lpd["dynamic"], lpd[v]) for v in ("static", "reset")}
    out["posterior_predictive"] = {v: posterior_predictive(v, seasons, g) for v in SUBDIRS}
    ev = settings.data_dir / "runs" / "bayes_pts_eval_2018_2024.json"
    if ev.exists():
        e = json.loads(ev.read_text())
        out["vs_baselines"] = {k: {"logloss": m["metrics"]["logloss"], "vs_vegas_logloss": m.get("vs_vegas", {}).get("logloss")} for k, m in e["models"].items()}
        out["spa_p"] = {k: v["spa"]["p_consistent"] for k, v in e["tests"].items()}
    if checks:
        from nflml.models import bayes_checks as bc
        out["prior_predictive"] = bc.prior_predictive(60)
        out["sbc_latent"] = bc.sbc_latent(20)
        out["sbc_hyper"] = bc.sbc_hyper(30)
    return out


@functools.lru_cache(maxsize=4)
def component_predictors(comps: tuple[str, ...] | None = None):
    """One cached walk-forward filter per component (independent filters: correlation between a team's pass and run strength is ignored)."""
    from nflml.backtest.components import COMPONENTS, component_obs, scale_constants, team_game_components
    from nflml.data.pbp import load_pbp

    tg = team_game_components(load_pbp())
    const = scale_constants(tg)
    out = {}
    for c in comps or COMPONENTS:
        out[c] = bayes_points_predictor(cache_dir=settings.data_dir / "runs" / "bayes_comp" / c, obs=component_obs(tg, c, const))
    return out, const


def run_components(seasons: list[int], comps: tuple[str, ...] | None = None) -> dict:
    preds, const = component_predictors(comps)
    for c, p in preds.items():
        for s in seasons:
            p.compute(s)
    return const
