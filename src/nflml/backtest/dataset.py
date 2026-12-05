"""Build the backtest table: one row per QB/RB/WR player-game with point-in-time rung features."""
import polars as pl

from nflml.config import settings
from nflml.data.scoring import ppr_points
from nflml.features.pit import ewma_prior, expanding_group_mean_prior

POSITIONS = ["QB", "RB", "WR"]
HALF_LIFE = 4.0  # games; tuned on validation seasons later


TEAM_FIX = {"OAK": "LV", "SD": "LAC", "STL": "LA", "LAR": "LA"}


def _norm(col: str) -> pl.Expr:
    return pl.col(col).replace(TEAM_FIX).alias(col)


def _raw(name: str) -> pl.DataFrame:
    return pl.read_parquet(settings.raw_dir / f"{name}.parquet")


def team_games() -> pl.DataFrame:
    """Per team-game Vegas context. nflverse: spread_line > 0 => home favored."""
    s = _raw("schedules").filter(pl.col("game_type") == "REG").drop_nulls(["spread_line", "total_line"])
    s = s.with_columns(
        pl.col("gameday").str.to_date(), _norm("home_team"), _norm("away_team")
    )
    home = s.select(
        "season", "week", "gameday",
        pl.col("home_team").alias("team"), pl.col("away_team").alias("opp"),
        (pl.col("total_line") / 2 + pl.col("spread_line") / 2).alias("implied_pts"),
        pl.col("spread_line").alias("team_spread"), "total_line",
    )
    away = s.select(
        "season", "week", "gameday",
        pl.col("away_team").alias("team"), pl.col("home_team").alias("opp"),
        (pl.col("total_line") / 2 - pl.col("spread_line") / 2).alias("implied_pts"),
        (-pl.col("spread_line")).alias("team_spread"), "total_line",
    )
    return pl.concat([home, away])


def build_dataset() -> pl.DataFrame:
    ps = (
        _raw("player_stats")
        .filter((pl.col("season_type") == "REG") & pl.col("position").is_in(POSITIONS))
        .with_columns(ppr_points())
        .select("season", "week", "player_id", "player_display_name", "position", "team", "ppr_points")
        .with_columns(_norm("team"))
    )
    opp = (
        _raw("ff_opportunity")
        .select(
            pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "player_id",
            pl.col("total_fantasy_points_exp").alias("xfp"),
        )
        .drop_nulls("player_id")
        .sort("season", "week", "player_id", "xfp", nulls_last=True)
        .unique(["season", "week", "player_id"], keep="first", maintain_order=True)
    )
    df = ps.join(opp, on=["season", "week", "player_id"], how="left")
    df = df.join(team_games(), on=["season", "week", "team"], how="left")

    # rung features: strictly prior information only
    df = ewma_prior(df, "ppr_points", "player_id", HALF_LIFE, "l0_ewma")
    df = ewma_prior(df, "xfp", "player_id", HALF_LIFE, "xfp_ewma")
    df = expanding_group_mean_prior(df, "ppr_points", "position", "pos_prior")
    df = df.with_columns(
        pl.col("l0_ewma").fill_null(pl.col("pos_prior")).alias("l0"),
        pl.col("xfp_ewma").fill_null(pl.col("l0_ewma")).fill_null(pl.col("pos_prior")).alias("xfp_rung"),
    )
    return df.sort("season", "week", "position", "player_id")


def attach_ecr(df: pl.DataFrame) -> pl.DataFrame:
    """Latest weekly FantasyPros ECR rank scraped strictly before the game's gameday (<= 5d old; Thursday games get no ECR because scrapes are Fridays)."""
    ids = _raw("ff_playerids").select(
        pl.col("fantasypros_id").cast(pl.Utf8).alias("fp_id"), pl.col("gsis_id").alias("player_id")
    ).drop_nulls().unique("fp_id")
    ecr = (
        _raw("ff_rankings")
        .filter(pl.col("page_type").is_in(["weekly-qb", "weekly-rb", "weekly-wr"]))
        .select(pl.col("id").cast(pl.Utf8).alias("fp_id"), pl.col("scrape_date").cast(pl.Date), pl.col("ecr").alias("ecr_rank"))
        .join(ids, on="fp_id", how="inner")
        .select("player_id", "scrape_date", "ecr_rank")
        .unique(["player_id", "scrape_date"])
        .sort("scrape_date")
    )
    left = df.with_columns((pl.col("gameday") - pl.duration(days=1)).alias("_cutoff")).sort("_cutoff")
    out = left.join_asof(
        ecr, left_on="_cutoff", right_on="scrape_date", by="player_id",
        strategy="backward", tolerance="4d",
    )
    return out.drop("_cutoff").sort("season", "week", "position", "player_id")
