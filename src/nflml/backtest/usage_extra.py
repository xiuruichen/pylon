"""Does participation and depth-chart information improve the learned usage model? (chunk 7)

Player-level, point-in-time features added to the existing usage model (`models/usage.py`, a LightGBM on EWMA priors):
  on_prior, pass_on_prior, rush_on_prior   exponentially weighted share of the team's offensive snaps, dropbacks and rushes the player was on the field for, over
                                           strictly earlier games (from participation data, 2016 to 2025), joined as of the roster row's week
  last_on                                  the same measure in the player's latest earlier game
  depth_rank                               the player's depth-chart position for the week (1 = starter), published before kickoff
Participation is not published for 2026 yet, so any model that uses it cannot be served live this season (train/serve skew rule): the comparison below is a
retrospective answer to "would it help", not a deployment.
"""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.dataset import _norm
from nflml.config import settings
from nflml.data.extra import load_extra
from nflml.models.usage import FEATURES, UsageModel

HALF_LIFE = 3.0
EXTRA = ["on_prior", "pass_on_prior", "rush_on_prior", "last_on", "depth_rank"]


def player_snap_table(plays: pl.DataFrame | None = None, part: pl.DataFrame | None = None) -> pl.DataFrame:
    """Per player-game share of the team's offensive plays, dropbacks and rushes he was on the field for, with point-in-time priors."""
    plays = plays if plays is not None else load_extra("plays")
    part = part if part is not None else load_extra("participation")
    p = plays.filter((pl.col("season_type") == "REG") & pl.col("play_type").is_in(["pass", "run"]) & (pl.col("two_point_attempt").fill_null(0) != 1)).select(
        "game_id", pl.col("play_id").cast(pl.Int64), "season", "week", _norm("posteam").alias("team"), (pl.col("play_type") == "pass").alias("is_pass"))
    q = part.select(pl.col("nflverse_game_id").alias("game_id"), pl.col("play_id").cast(pl.Int64), "offense_players").filter(pl.col("offense_players").fill_null("") != "").unique(
        ["game_id", "play_id"])
    d = p.join(q, on=["game_id", "play_id"], how="inner")
    tot = d.group_by("game_id", "team").agg(pl.len().alias("n"), pl.col("is_pass").sum().alias("n_pass"))
    ex = d.with_columns(pl.col("offense_players").str.split(";").alias("pid")).explode("pid").filter(pl.col("pid") != "")
    s = ex.group_by("game_id", "season", "week", "team", "pid").agg(pl.len().alias("snaps"), pl.col("is_pass").sum().alias("pass_snaps")).join(tot, on=["game_id", "team"])
    s = s.select("season", "week", "team", pl.col("pid").alias("player_id"), (pl.col("snaps") / pl.col("n")).alias("on"),
                 (pl.col("pass_snaps") / pl.col("n_pass").clip(1, None)).alias("pass_on"),
                 ((pl.col("snaps") - pl.col("pass_snaps")) / (pl.col("n") - pl.col("n_pass")).clip(1, None)).alias("rush_on"))
    s = s.unique(["player_id", "season", "week"], keep="first").sort("player_id", "season", "week")
    s = s.with_columns((pl.col("season") * 100 + pl.col("week")).alias("key"))
    for c in ("on", "pass_on", "rush_on"):       # state AFTER the game; add_extras joins it only to strictly later games
        s = s.with_columns(pl.col(c).ewm_mean(half_life=HALF_LIFE, ignore_nulls=True, min_samples=1).over("player_id").alias(f"{c}_post"))
    return s.select("player_id", "key", pl.col("on_post").alias("on_prior"), pl.col("pass_on_post").alias("pass_on_prior"), pl.col("rush_on_post").alias("rush_on_prior"),
                    pl.col("on").alias("last_on"))


def depth_table(seasons: list[int] | None = None) -> pl.DataFrame:
    d = load_extra("depth", seasons)
    d = d.filter((pl.col("game_type") == "REG") & (pl.col("formation") == "Offense") & pl.col("week").is_not_null())
    return d.select("season", "week", _norm("club_code").alias("team"), pl.col("gsis_id").alias("player_id"), pl.col("depth_team").cast(pl.Float64, strict=False).alias("depth_rank")).group_by(
        "season", "week", "team", "player_id").agg(pl.col("depth_rank").min())


def add_extras(ros: pl.DataFrame, snaps: pl.DataFrame, depth: pl.DataFrame) -> pl.DataFrame:
    """Join the participation state of the player's latest STRICTLY EARLIER game (as-of join), so a player with no offensive snaps in the current game still gets
    his history and the absence of a row carries no information about the current game."""
    r = ros.with_columns((pl.col("season") * 100 + pl.col("week")).cast(pl.Int64).alias("key")).sort("key")
    s = snaps.with_columns(pl.col("key").cast(pl.Int64)).sort("key")
    r = r.join_asof(s, on="key", by="player_id", strategy="backward", allow_exact_matches=False)
    return r.drop("key").join(depth, on=["season", "week", "team", "player_id"], how="left")


def _score(d: pl.DataFrame, pred: str, label: str) -> dict:
    y, p = d[label].to_numpy(), d[pred].fill_null(0).to_numpy()
    g = d.with_columns(pl.col(pred).fill_null(0)).group_by("season", "week", "team").agg(pl.corr(pl.col(pred).rank(), pl.col(label).rank()).alias("rho"), pl.len().alias("n")).filter(pl.col("n") >= 4)
    return {"mae": float(np.abs(y - p).mean()), "spearman_within_team": float(g["rho"].drop_nans().drop_nulls().mean())}


def _paired(d: pl.DataFrame, a: str, b: str, label: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean absolute error of a minus b (negative = a better), team-game clustered bootstrap."""
    e = d.with_columns((pl.col(label) - pl.col(a).fill_null(0)).abs().alias("ea"), (pl.col(label) - pl.col(b).fill_null(0)).abs().alias("eb"))
    g = e.group_by("season", "week", "team").agg((pl.col("ea") - pl.col("eb")).sum().alias("s"), pl.len().alias("n"))
    s, n = g["s"].to_numpy(), g["n"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (n_boot, len(s)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    return {"mae_diff": float(s.sum() / n.sum()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))]}


def run(dev: list[int] | None = None, validation: list[int] | None = None, first_train: int = 2016) -> dict:
    from nflml.backtest.player_dataset import player_game_table
    from nflml.backtest.rosters import build_rosters
    from nflml.backtest.team_dataset import team_game_table

    dev, validation = dev or [2019, 2020, 2021, 2022, 2023], validation or [2024]
    seasons = list(range(2014, max(validation) + 1))
    ros = build_rosters(player_game_table(3.0), team_game_table(), seasons)
    ros = add_extras(ros, player_snap_table(), depth_table())
    out = {"features": {"base": FEATURES, "extra": EXTRA}, "dev": dev, "validation": validation}
    rows = []
    for s in dev + validation:
        tr = ros.filter((pl.col("season") >= first_train) & (pl.col("season") < s) & pl.col("played"))
        te = ros.filter((pl.col("season") == s) & pl.col("played"))
        a = UsageModel().fit(tr).predict(te).rename({"tgt_share_model": "tgt_base", "carry_share_model": "car_base"})
        b = UsageModel(FEATURES + EXTRA).fit(tr).predict(te)
        rows.append(a.with_columns(pl.Series("tgt_extra", b["tgt_share_model"]), pl.Series("car_extra", b["carry_share_model"])))
    d = pl.concat(rows)
    for name, seas in (("dev", dev), ("validation", validation)):
        x = d.filter(pl.col("season").is_in(seas))
        t = x.filter(pl.col("position").is_in(["RB", "WR"])).drop_nulls("tgt_share")
        c = x.drop_nulls("carry_share")
        res = {"targets": {"n": t.height, **{k: _score(t, col, "tgt_share") for k, col in (("ewma_prior", "tgt_share_prior"), ("base", "tgt_base"), ("extra", "tgt_extra"))},
                           "extra_minus_base": _paired(t, "tgt_extra", "tgt_base", "tgt_share"), "base_minus_prior": _paired(t, "tgt_base", "tgt_share_prior", "tgt_share")},
               "carries": {"n": c.height, **{k: _score(c, col, "carry_share") for k, col in (("ewma_prior", "carry_share_prior"), ("base", "car_base"), ("extra", "car_extra"))},
                           "extra_minus_base": _paired(c, "car_extra", "car_base", "carry_share"), "base_minus_prior": _paired(c, "car_base", "carry_share_prior", "carry_share")}}
        out[name] = res
    out["coverage"] = {"share_rows_with_participation_prior": float(d["on_prior"].is_not_null().mean()), "share_rows_with_depth": float(d["depth_rank"].is_not_null().mean())}
    p = settings.data_dir / "runs" / f"usage_extra_{datetime.now():%Y%m%d_%H%M%S}.json"
    p.write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
