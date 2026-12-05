"""Margin-aware Elo: the standard public baseline for game results (no market, no play-by-play).

Ratings update after each game in kickoff order, so a game's pre-game rating uses only earlier games. Between seasons each rating regresses a
fraction toward the mean. Hyperparameters (K, home edge, carryover) are chosen on seasons up to a cutoff only (`select_params`), never on the
seasons they are later scored on.
"""
import math
from dataclasses import dataclass

import numpy as np
import polars as pl

MEAN = 1500.0


@dataclass(frozen=True)
class EloParams:
    k: float = 20.0
    hfa: float = 48.0         # home edge in Elo points
    carry: float = 0.67       # share of a rating kept across the off-season
    mov: bool = True          # margin-of-victory multiplier (FiveThirtyEight form)
    pts_per_elo: float = 25.0 # Elo points per point of expected margin


def run_elo(games: pl.DataFrame, p: EloParams) -> pl.DataFrame:
    """Sequential pass over games (needs season, week, gameday, game_id, home_team, away_team, home_score, away_score).
    Returns game_id with the pre-game Elo difference (home incl. edge minus away), p_home and expected margin; unplayed games are predicted, not learned from."""
    g = games.sort("season", "week", "gameday", "game_id")
    rating: dict[str, float] = {}
    last_season = None
    out = []
    for r in g.iter_rows(named=True):
        if r["season"] != last_season:
            for t in rating:
                rating[t] = MEAN + p.carry * (rating[t] - MEAN)
            last_season = r["season"]
        rh, ra = rating.get(r["home_team"], MEAN), rating.get(r["away_team"], MEAN)
        diff = rh + p.hfa - ra
        ph = 1.0 / (1.0 + 10 ** (-diff / 400.0))
        out.append((r["game_id"], diff, ph, diff / p.pts_per_elo))
        if r["home_score"] is None or r["away_score"] is None:
            continue
        margin = r["home_score"] - r["away_score"]
        s = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        mult = 1.0
        if p.mov and margin != 0:
            winner_diff = diff if margin > 0 else -diff
            mult = math.log(abs(margin) + 1) * 2.2 / (winner_diff * 0.001 + 2.2)
        delta = p.k * mult * (s - ph)
        rating[r["home_team"]] = rh + delta
        rating[r["away_team"]] = ra - delta
    return pl.DataFrame(out, schema=["game_id", "elo_diff", "elo_p_home", "elo_margin"], orient="row")


def select_params(games: pl.DataFrame, upto: int) -> EloParams:
    """Grid search K and home edge by log loss on games of seasons in [2014, upto]; ratings still warm up from 2012."""
    best, best_ll = EloParams(), 9.0
    for k in (12.0, 16.0, 20.0, 24.0, 30.0):
        for hfa in (35.0, 48.0, 60.0, 72.0):
            for carry in (0.6, 0.75, 0.9):
                prm = EloParams(k=k, hfa=hfa, carry=carry)
                e = run_elo(games.filter(pl.col("season") <= upto), prm).join(games.select("game_id", "season", "home_win"), on="game_id")
                e = e.filter((pl.col("season") >= 2014) & pl.col("home_win").is_not_null())
                p = np.clip(e["elo_p_home"].to_numpy(), 1e-6, 1 - 1e-6)
                y = e["home_win"].to_numpy()
                ll = float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())
                if ll < best_ll:
                    best, best_ll = prm, ll
    return best
