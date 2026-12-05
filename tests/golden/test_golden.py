"""Golden tests against real nflverse data. Skipped until `python -m nflml.data.ingest` has run."""
import polars as pl
import pytest

from nflml.config import settings
from nflml.data.scoring import ppr_points

STATS = settings.raw_dir / "player_stats.parquet"
SCHED = settings.raw_dir / "schedules.parquet"


@pytest.mark.skipif(not STATS.exists(), reason="run ingest first")
def test_ppr_reproduces_nflverse():
    df = pl.read_parquet(STATS).filter(pl.col("position").is_in(["QB", "RB", "WR"]))
    out = df.with_columns(ppr_points()).select(
        (pl.col("ppr_points") - pl.col("fantasy_points_ppr")).abs().alias("err")
    )
    assert out["err"].max() < 1e-6, f"max err {out['err'].max()}"


@pytest.mark.skipif(not SCHED.exists(), reason="run ingest first")
def test_spread_sign_convention():
    # nflverse: spread_line > 0 means the HOME team is favored
    df = pl.read_parquet(SCHED).drop_nulls(["spread_line", "home_score", "away_score"])
    corr = df.select(
        pl.corr("spread_line", pl.col("home_score") - pl.col("away_score"))
    ).item()
    assert corr > 0.3, corr
