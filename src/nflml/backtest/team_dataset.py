"""Team-game table for Stage 1: outcomes, Vegas context, and point-in-time priors."""
import polars as pl

from nflml.backtest.dataset import TEAM_FIX, _norm, _raw
from nflml.features.pit import ewma_prior

HALF_LIFE = 6.0  # games


def team_game_table(future: tuple[int, int] | None = None) -> pl.DataFrame:
    """future=(season, week) additionally includes that week's UNPLAYED games (Vegas lines required) with null outcomes."""
    sched = _raw("schedules").filter(pl.col("game_type") == "REG").drop_nulls(["spread_line", "total_line"])
    played = pl.col("home_score").is_not_null() & pl.col("away_score").is_not_null()
    if future:
        sched = sched.filter(played | ((pl.col("season") == future[0]) & (pl.col("week") == future[1])))
    else:
        sched = sched.filter(played)
    sched = sched.with_columns(_norm("home_team"), _norm("away_team"))
    base = pl.concat([
        sched.select("season", "week", pl.col("home_team").alias("team"), pl.col("away_team").alias("opp"),
                     pl.lit(True).alias("is_home"), pl.col("home_score").alias("pts"), pl.col("away_score").alias("opp_pts"),
                     (pl.col("total_line") / 2 + pl.col("spread_line") / 2).alias("implied_pts"),
                     pl.col("spread_line").alias("spread"), "total_line"),
        sched.select("season", "week", pl.col("away_team").alias("team"), pl.col("home_team").alias("opp"),
                     pl.lit(False).alias("is_home"), pl.col("away_score").alias("pts"), pl.col("home_score").alias("opp_pts"),
                     (pl.col("total_line") / 2 - pl.col("spread_line") / 2).alias("implied_pts"),
                     (-pl.col("spread_line")).alias("spread"), "total_line"),
    ])
    ts = (
        _raw("team_stats").filter(pl.col("season_type") == "REG")
        .with_columns(_norm("team"))
        .select("season", "week", "team",
                (pl.col("attempts") + pl.col("sacks_suffered")).alias("dropbacks"),
                (pl.col("attempts") + pl.col("sacks_suffered") + pl.col("carries")).alias("plays"),
                (pl.col("passing_tds") + pl.col("rushing_tds")).alias("tds"))
        .with_columns((pl.col("dropbacks") / pl.col("plays")).alias("share"))
    )
    df = base.join(ts, on=["season", "week", "team"], how="left")
    df = df.filter(pl.col("plays").is_not_null() | pl.col("pts").is_null())  # keep unplayed rows only when outcomes are null
    # opponent's offense in the same game => the defense's "share allowed" and the opp's pace
    opp = df.select("season", "week", pl.col("team").alias("opp"),
                    pl.col("share").alias("opp_share"), pl.col("plays").alias("opp_plays"))
    df = df.join(opp, on=["season", "week", "opp"], how="left")
    df = df.with_columns((pl.col("pts") - pl.col("opp_pts")).alias("margin"))
    df = ewma_prior(df, "plays", "team", HALF_LIFE, "plays_prior")
    df = ewma_prior(df, "share", "team", HALF_LIFE, "share_prior")
    df = ewma_prior(df, "opp_share", "team", HALF_LIFE, "def_share_prior")
    # opponent-side priors, joined by (season, week, team=opp)
    pri = df.select("season", "week", pl.col("team").alias("opp"),
                    pl.col("plays_prior").alias("opp_plays_prior"),
                    pl.col("def_share_prior").alias("opp_def_share_prior"))
    df = df.join(pri, on=["season", "week", "opp"], how="left")
    league = {c: df[c].mean() for c in ("plays", "share")}
    return df.with_columns(
        pl.col("plays_prior").fill_null(league["plays"]),
        pl.col("opp_plays_prior").fill_null(league["plays"]),
        pl.col("share_prior").fill_null(league["share"]),
        pl.col("def_share_prior").fill_null(league["share"]),
        pl.col("opp_def_share_prior").fill_null(league["share"]),
    ).sort("season", "week", "team")
