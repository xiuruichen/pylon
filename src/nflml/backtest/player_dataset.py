"""Player-game rows with point-in-time usage/efficiency priors for the Stage 2/3 engine."""
import polars as pl

from nflml.backtest.dataset import POSITIONS, _norm, _raw
from nflml.features.pit import ewma_prior

HALF_LIFE = 6.0
SHARE_EWMA = ["tgt_share", "carry_share", "att_share", "tgt_pg", "rec_pg", "recyd_pg", "car_pg", "rushyd_pg"]


def player_game_table(half_life: float = HALF_LIFE) -> pl.DataFrame:
    ps = (
        _raw("player_stats").filter((pl.col("season_type") == "REG") & pl.col("position").is_in(POSITIONS))
        .with_columns(_norm("team"))
        .with_columns((pl.col("sack_fumbles_lost") + pl.col("rushing_fumbles_lost") + pl.col("receiving_fumbles_lost")).alias("fum_lost"))
    )
    ts = (
        _raw("team_stats").filter(pl.col("season_type") == "REG").with_columns(_norm("team"))
        .select("season", "week", "team", pl.col("targets").alias("t_tgt"), pl.col("carries").alias("t_car"),
                pl.col("attempts").alias("t_att"))
    )
    df = ps.join(ts, on=["season", "week", "team"], how="inner").with_columns(
        (pl.col("targets") / pl.col("t_tgt")).alias("tgt_share"),
        (pl.col("carries") / pl.col("t_car")).alias("carry_share"),
        (pl.col("attempts") / pl.col("t_att")).alias("att_share"),
        pl.col("targets").alias("tgt_pg"), pl.col("receptions").alias("rec_pg"),
        pl.col("receiving_yards").alias("recyd_pg"), pl.col("carries").alias("car_pg"),
        pl.col("rushing_yards").alias("rushyd_pg"),
    )
    base = df.sort("player_id", "season", "week")
    for c in SHARE_EWMA:
        base = ewma_prior(base, c, "player_id", half_life, f"{c}_prior")
        # state AFTER this game: lets a later game use the player even if he sat out in between
        base = base.with_columns(
            pl.col(c).ewm_mean(half_life=half_life, ignore_nulls=True, min_samples=1).over("player_id").alias(f"{c}_post")
        )
    idx = (
        _raw("team_stats").filter(pl.col("season_type") == "REG").with_columns(_norm("team"))
        .select("season", "week", "team").sort("team", "season", "week")
        .with_columns(pl.int_range(pl.len()).over("team").alias("tg_idx"))
    )
    return base.join(idx, on=["season", "week", "team"], how="left").sort("season", "week", "team", "player_id")


def team_other_shares(half_life: float = HALF_LIFE) -> pl.DataFrame:
    """Per team-game share of targets/carries going to players OUTSIDE QB/RB/WR (TEs, FBs, ...), with EWMA prior."""
    ps = (
        _raw("player_stats").filter((pl.col("season_type") == "REG") & pl.col("position").is_in(POSITIONS))
        .with_columns(_norm("team")).group_by("season", "week", "team")
        .agg(pl.col("targets").sum().alias("l_tgt"), pl.col("carries").sum().alias("l_car"),
             pl.col("receptions").sum().alias("l_rec"), pl.col("receiving_yards").sum().alias("l_yds"))
    )
    ts = (
        _raw("team_stats").filter(pl.col("season_type") == "REG").with_columns(_norm("team"))
        .select("season", "week", "team", pl.col("targets").alias("t_tgt"), pl.col("carries").alias("t_car"),
                pl.col("receptions").alias("t_rec"), pl.col("receiving_yards").alias("t_yds"))
    )
    d = ts.join(ps, on=["season", "week", "team"], how="left").with_columns(
        (1 - pl.col("l_tgt").fill_null(0) / pl.col("t_tgt")).clip(0, 1).alias("other_tgt_share"),
        (1 - pl.col("l_car").fill_null(0) / pl.col("t_car")).clip(0, 1).alias("other_car_share"),
        (pl.col("t_tgt") - pl.col("l_tgt").fill_null(0)).alias("o_tgt"),
        (pl.col("t_car") - pl.col("l_car").fill_null(0)).alias("o_car"),
        (pl.col("t_rec") - pl.col("l_rec").fill_null(0)).alias("o_rec"),
        (pl.col("t_yds") - pl.col("l_yds").fill_null(0)).alias("o_yds"),
    )
    d = ewma_prior(d, "other_tgt_share", "team", half_life, "other_tgt_share_prior")
    d = ewma_prior(d, "other_car_share", "team", half_life, "other_car_share_prior")
    return d.with_columns(
        pl.col("other_tgt_share_prior").fill_null(0.2), pl.col("other_car_share_prior").fill_null(0.04)
    )
