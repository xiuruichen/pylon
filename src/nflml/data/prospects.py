"""Prospect table: draft capital + combine measurables + age for drafted QB/RB/WR, with rookie-year outcomes.

Features are DRAFT-TIME information only (nothing from an NFL game). Outcomes are kept in separate columns (`y*`).
"""
import polars as pl

from nflml.backtest.dataset import _raw

POSITIONS = ["QB", "RB", "WR"]
FIRST_CLASS, LAST_OUTCOME_CLASS = 2000, 2025  # 2026 rookies are still playing their first season


def _height_in(col: str = "ht") -> pl.Expr:
    parts = pl.col(col).cast(pl.Utf8).str.split("-")
    return (parts.list.get(0).cast(pl.Float64, strict=False) * 12 + parts.list.get(1).cast(pl.Float64, strict=False)).alias("ht_in")


def _season_games(season: pl.Expr) -> pl.Expr:
    return pl.when(season >= 2021).then(17).otherwise(16)


def rookie_outcomes() -> pl.DataFrame:
    """Rookie-year and second-year PPR totals per player, scaled to a 16-game season (games missed count as zero)."""
    cols = ["season", "week", "season_type", "player_id", "fantasy_points_ppr"]
    s = pl.concat([_raw("player_stats_early").select(cols), _raw("player_stats").select(cols)]).filter(pl.col("season_type") == "REG")
    per = s.group_by("player_id", "season").agg(pl.col("fantasy_points_ppr").sum().alias("pts"), pl.len().alias("games"))
    return per.with_columns((pl.col("pts") * 16 / _season_games(pl.col("season"))).alias("pts16"))


def prospect_table() -> pl.DataFrame:
    draft = _raw("draft_picks").filter(pl.col("position").is_in(POSITIONS) & pl.col("season").is_between(FIRST_CLASS, 2026)).select(
        pl.col("season").alias("cls"), "round", "pick", "team", "pfr_player_id", pl.col("pfr_player_name").alias("name"), "position",
        "college", pl.col("age").alias("age_listed"))
    comb = _raw("combine").select("pfr_id", "ht", "wt", "forty", "vertical", "broad_jump", "cone", "shuttle", "bench").unique("pfr_id")
    ppl = _raw("players").select("pfr_id", pl.col("gsis_id").alias("player_id"), "birth_date", "college_conference").unique("pfr_id")
    t = (draft.join(comb, left_on="pfr_player_id", right_on="pfr_id", how="left")
         .join(ppl, left_on="pfr_player_id", right_on="pfr_id", how="left")
         .with_columns(_height_in()))
    t = t.with_columns(
        ((pl.date(pl.col("cls"), 4, 25) - pl.col("birth_date").cast(pl.Utf8).str.to_date(strict=False)).dt.total_days() / 365.25).alias("age_birth"),
    ).with_columns(
        pl.coalesce("age_birth", "age_listed").alias("age"),
        pl.col("pick").cast(pl.Float64).log().alias("log_pick"),
        (pl.col("wt") * 703 / pl.col("ht_in") ** 2).alias("bmi"),
        (pl.col("wt") * 200 / pl.col("forty") ** 4).alias("speed_score"),
        pl.col("forty").is_null().alias("forty_missing"),
        (pl.col("vertical").is_null() & pl.col("broad_jump").is_null()).alias("jumps_missing"),
        (pl.col("cone").is_null() & pl.col("shuttle").is_null()).alias("agility_missing"),
        pl.col("bench").is_null().alias("bench_missing"),
        pl.col("wt").is_null().alias("no_combine"),
    )
    out = rookie_outcomes()
    y1 = out.select(pl.col("player_id"), pl.col("season").alias("cls"), pl.col("pts16").alias("y1"), pl.col("games").alias("y1_games"))
    y2 = out.select(pl.col("player_id"), (pl.col("season") - 1).alias("cls"), pl.col("pts16").alias("y2"))
    t = t.join(y1, on=["player_id", "cls"], how="left").join(y2, on=["player_id", "cls"], how="left")
    # drafted but never recorded a stat line that season = 0 points (valid outcome for classes with complete data)
    done = pl.col("cls") <= LAST_OUTCOME_CLASS
    t = t.with_columns(
        pl.when(done).then(pl.col("y1").fill_null(0.0)).otherwise(None).alias("y1"),
        pl.when(done).then(pl.col("y1_games").fill_null(0)).otherwise(None).alias("y1_games"),
        pl.when(pl.col("cls") <= LAST_OUTCOME_CLASS - 1).then(pl.col("y2").fill_null(0.0)).otherwise(None).alias("y2"),
    )
    return t.sort("cls", "pick")
