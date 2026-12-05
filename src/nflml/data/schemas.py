"""Schema guards for upstream nflverse drift. Fail loudly instead of silently mis-scoring."""
import pandera.polars as pa
import polars as pl

from nflml.data.scoring import PPR_WEIGHTS

PLAYER_STATS = pa.DataFrameSchema(
    {
        "season": pa.Column(pl.Int32),
        "week": pa.Column(pl.Int32, pa.Check.in_range(1, 22)),
        "player_id": pa.Column(pl.String, nullable=True),
        "position": pa.Column(pl.String, nullable=True),
        "fantasy_points_ppr": pa.Column(pl.Float64, nullable=True),
        **{c: pa.Column(nullable=True) for c in PPR_WEIGHTS},
    },
    strict=False,
)

SCHEDULES = pa.DataFrameSchema(
    {
        "season": pa.Column(pl.Int32),
        "week": pa.Column(pl.Int32),
        "game_type": pa.Column(pl.String),
        "home_team": pa.Column(pl.String),
        "away_team": pa.Column(pl.String),
        "spread_line": pa.Column(pl.Float64, nullable=True),
        "total_line": pa.Column(pl.Float64, nullable=True),
    },
    strict=False,
)


def validate_raw(player_stats: pl.DataFrame, schedules: pl.DataFrame) -> None:
    PLAYER_STATS.validate(player_stats)
    SCHEDULES.validate(schedules)
