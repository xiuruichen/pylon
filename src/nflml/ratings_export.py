"""Team ratings for the dashboard's Matchup panel: the points-only dynamic Bayesian filter's state before the next unplayed week (chunk 3), with posterior spread.

Offense and defense ratings are points per team-game relative to the league average (a positive defense rating means the defense allows more points). Spread is one
posterior standard deviation of the rating, including uncertainty about the filter's hyperparameters. The filter uses only results from earlier weeks.
"""
import json

import numpy as np
import polars as pl

from nflml.backtest.bayes_games import bayes_points_predictor
from nflml.backtest.team_games import schedule_rows
from nflml.config import ROOT, settings


def export(season: int = 2026, out=None) -> dict:
    s = schedule_rows().filter(pl.col("season") == season)
    nxt = int(s.filter(pl.col("home_score").is_null())["week"].min())
    cache = settings.data_dir / "runs" / "bayes_pts"
    p = bayes_points_predictor(cache_dir=cache)
    games = p.compute(season)["games"].filter((pl.col("season") == season) & (pl.col("week") == nxt))
    z = np.load(cache / f"ratings_{season}.npz", allow_pickle=True)
    keys = [tuple(k) for k in z["keys"].tolist()]
    t = keys.index((season, nxt))
    teams = [str(x) for x in z["teams"]]
    n = len(teams)
    mean, var = z["mean"][t], z["var"][t]
    res = {"season": season, "week": nxt, "league_points": float(mean[0]), "teams": {}, "games": []}
    for i, tm in enumerate(teams):
        res["teams"][tm] = {"off": float(mean[1 + i]), "off_sd": float(np.sqrt(var[1 + i])), "def": float(mean[1 + n + i]), "def_sd": float(np.sqrt(var[1 + n + i]))}
    sched = s.filter(pl.col("week") == nxt).select("game_id", "home_team", "away_team")
    for r in games.join(sched, on="game_id").iter_rows(named=True):
        res["games"].append({"home": r["home_team"], "away": r["away_team"], "mu_home": r["mu_home"], "mu_away": r["mu_away"], "sd_margin": float(np.sqrt(r["var_margin"]))})
    path = out or ROOT / "dashboard" / "data" / "ratings.json"
    path.write_text(json.dumps(res, separators=(",", ":")), encoding="utf-8")
    return res
