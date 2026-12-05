"""Pre-game rosters: the single source of truth for who a team might play and what we know about them.

A player is rostered for a team-game if he appeared for that team in its previous WINDOW games; his features
are his state after his last appearance, and p_active is his appearance rate. Nothing from the target game
(other than the realized labels, kept in separate columns) is used.
"""
import polars as pl

from nflml.backtest.dataset import _norm, _raw

WINDOW = 6
LABELS = ["tgt_share", "carry_share", "att_share"]


def team_index(future: pl.DataFrame | None = None) -> pl.DataFrame:
    """Per-team game counter. `future` (season, week, team) rows are appended as each team's next games."""
    base = _raw("team_stats").filter(pl.col("season_type") == "REG").with_columns(_norm("team")).select("season", "week", "team")
    if future is not None and future.height:
        base = pl.concat([base, future.select("season", "week", "team").with_columns(
            pl.col("season").cast(base.schema["season"]), pl.col("week").cast(base.schema["week"]))])
    return base.sort("team", "season", "week").with_columns(pl.int_range(pl.len()).over("team").alias("n"))


def build_rosters(players: pl.DataFrame, tg: pl.DataFrame, seasons: list[int], future: pl.DataFrame | None = None) -> pl.DataFrame:
    post = [c for c in players.columns if c.endswith("_post")]
    priors = [c.replace("_post", "_prior") for c in post]
    hist = (
        players.select(pl.col("tg_idx").alias("h_idx"), "team", "player_id", "position", *post)
        .drop_nulls("h_idx").rename(dict(zip(post, priors)))
    )
    T = team_index(future).filter(pl.col("season").is_in(seasons))
    j = T.join(hist, on="team").filter((pl.col("h_idx") < pl.col("n")) & (pl.col("h_idx") >= pl.col("n") - WINDOW))
    r = (
        j.sort("h_idx").group_by(["season", "week", "team", "n", "player_id"], maintain_order=True)
        .agg(pl.col("position").last(), *[pl.col(c).last() for c in priors], pl.len().alias("n_app"))
        .with_columns((pl.col("n_app") / pl.min_horizontal(pl.lit(WINDOW), pl.col("n"))).clip(0.05, 1.0).alias("p_active"))
    )
    ctx = tg.select("season", "week", "team", "opp", "spread", "total_line", "implied_pts")
    r = r.join(ctx, on=["season", "week", "team"], how="left")
    key = ["season", "week", "team"]
    r = r.with_columns(
        pl.col("tgt_share_prior").fill_null(0).rank("ordinal", descending=True).over([*key, "position"]).alias("tgt_rank"),
        pl.col("carry_share_prior").fill_null(0).rank("ordinal", descending=True).over([*key, "position"]).alias("car_rank"),
        (pl.col("tgt_share_prior").fill_null(0) * pl.col("p_active")).sum().over(key).alias("_ts"),
        (pl.col("carry_share_prior").fill_null(0) * pl.col("p_active")).sum().over(key).alias("_cs"),
        pl.col("position").replace_strict({"QB": 0, "RB": 1, "WR": 2}, default=-1).alias("pos_code"),
    ).with_columns(
        (pl.col("tgt_share_prior") / pl.col("_ts").clip(0.05, None)).alias("tgt_share_rel"),
        (pl.col("carry_share_prior") / pl.col("_cs").clip(0.05, None)).alias("car_share_rel"),
    ).drop("_ts", "_cs")
    real = players.select(*key, "player_id", *LABELS).with_columns(pl.lit(True).alias("played"))
    r = r.join(real, on=[*key, "player_id"], how="left").with_columns(pl.col("played").fill_null(False))
    return r.sort(*key, "player_id")
