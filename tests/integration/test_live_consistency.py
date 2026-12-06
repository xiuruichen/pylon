"""Pseudo-live check: hide everything from (2026, week 12) on, forecast it via the live (future) path, and compare
with the backtest path that simulates the same already-played games. Features must match exactly and the
simulated means must agree up to Monte Carlo noise."""
import numpy as np
import polars as pl
import pytest

from nflml.backtest import dataset as ds, player_dataset as pd_, rosters as ros, team_dataset as td
from nflml.backtest.sim_ladder import simulate_season
from nflml.config import settings

SEASON, WEEK = 2026, 12
pytestmark = pytest.mark.skipif(
    not (settings.raw_dir / "snap_counts.parquet").exists()
    or pl.read_parquet(settings.raw_dir / "schedules.parquet").filter(pl.col("season") == SEASON)["week"].max() < WEEK,
    reason="needs ingested 2026 data")


def test_live_path_matches_backtest_path(monkeypatch):
    full, _ = simulate_season([SEASON], 400, train_end=SEASON - 1, allow_test=True)
    full_games = [g for g in full.games if g["week"] == WEEK]
    full = full.filter(pl.col("week") == WEEK)
    real_raw = ds._raw

    def hidden(name):
        d = real_raw(name)
        if name in ("player_stats", "team_stats", "ff_opportunity", "snap_counts"):
            return d.filter(~((pl.col("season").cast(pl.Int32) == SEASON) & (pl.col("week").cast(pl.Int32) >= WEEK)))
        if name == "schedules":
            return d.with_columns(
                pl.when((pl.col("season") == SEASON) & (pl.col("week") >= WEEK)).then(None).otherwise(pl.col(c)).alias(c)
                for c in ("home_score", "away_score"))
        return d

    for mod in (ds, pd_, ros, td):
        monkeypatch.setattr(mod, "_raw", hidden)
    live, _ = simulate_season([SEASON], 400, train_end=SEASON - 1, allow_test=True, future=(SEASON, WEEK))
    j = live.join(full, on=["player_id", "team"], suffix="_b")
    assert j.height > 150 and j.height >= 0.9 * min(live.height, full.height)
    # pre-game features must be identical, not merely close
    for f in ("p_active", "tgt_share_prior", "carry_share_prior", "att_share_prior"):
        a, b = j[f].fill_null(-9.0).to_numpy(), j[f + "_b"].fill_null(-9.0).to_numpy()
        assert np.allclose(a, b, atol=1e-12), f
    x, y = j["sim"].to_numpy(), j["sim_b"].to_numpy()
    ok = ~np.isnan(x) & ~np.isnan(y)
    assert np.corrcoef(x[ok], y[ok])[0, 1] > 0.99
    # two independent 400-sim means of players with sd ~7 pts differ by ~0.5 on average from noise alone
    assert np.abs(x[ok] - y[ok]).mean() < 0.7
    gl = {(g["home"], g["away"]): g for g in live.games}
    for g in full_games:
        if (g["home"], g["away"]) in gl:
            assert abs(gl[(g["home"], g["away"])]["pts_home"] - g["pts_home"]) < 2.2  # team-points sd ~10 => diff sd ~0.7 at 400 sims


def test_live_feature_frame_matches_training_table(monkeypatch):
    """The columns the stacker and P(active) consume must be built live exactly as in the walk-forward training table."""
    from nflml.backtest.walkforward import FINAL
    from nflml.forecast import live_frame

    if not FINAL.exists():
        pytest.skip("needs the walk-forward table (run `nflml walkforward` first)")
    table = pl.read_parquet(FINAL).filter((pl.col("season") == SEASON) & (pl.col("week") == WEEK))
    train = pl.read_parquet(FINAL)
    real_raw = ds._raw

    def hidden(name):
        d = real_raw(name)
        if name in ("player_stats", "team_stats", "ff_opportunity", "snap_counts"):
            return d.filter(~((pl.col("season").cast(pl.Int32) == SEASON) & (pl.col("week").cast(pl.Int32) >= WEEK)))
        if name == "schedules":
            return d.with_columns(
                pl.when((pl.col("season") == SEASON) & (pl.col("week") >= WEEK)).then(None).otherwise(pl.col(c)).alias(c)
                for c in ("home_score", "away_score"))
        return d

    for mod in (ds, pd_, ros, td):
        monkeypatch.setattr(mod, "_raw", hidden)
    live, _ = live_frame(SEASON, WEEK, 300, train)
    j = live.join(table, on=["player_id", "team"], suffix="_t")
    assert j.height > 150 and j.height >= 0.9 * min(live.height, table.height)
    for f in ("p_active", "l0", "ecr_wf", "ecr_rank", "implied_pts", "team_spread", "tgt_share_prior", "carry_share_prior"):
        a, b = j[f].cast(pl.Float64).fill_null(-9.0).to_numpy(), j[f + "_t"].cast(pl.Float64).fill_null(-9.0).to_numpy()
        assert np.allclose(a, b, atol=1e-9), f"train/serve skew in {f}: max diff {np.abs(a - b).max()}"
    ok = j["sim"].is_not_null() & j["sim_t"].is_not_null()
    x, y = j.filter(ok)["sim"].to_numpy(), j.filter(ok)["sim_t"].to_numpy()
    assert np.corrcoef(x, y)[0, 1] > 0.98 and np.abs(x - y).mean() < 0.8      # Monte Carlo noise only (300 vs 1000 sims)
