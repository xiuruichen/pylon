"""Same inputs, same seed -> bit-identical simulation (this failed once: a draw array came from an unordered group_by)."""
import numpy as np
import pytest

from nflml.backtest.sim_ladder import simulate_season
from nflml.config import settings

pytestmark = pytest.mark.skipif(not (settings.raw_dir / "snap_counts.parquet").exists(), reason="needs ingested data")


def test_replay_hiding_removes_future_and_restores():
    """replay.hidden_from itself (not a copy of its logic) must hide results at/after the cutoff and then restore the real readers."""
    import polars as pl

    from nflml.backtest import dataset as ds
    from nflml.replay import hidden_from

    real = ds._raw
    with hidden_from(2024, 10):
        ps = ds._raw("player_stats")
        assert ps.filter((pl.col("season") > 2024) | ((pl.col("season") == 2024) & (pl.col("week") >= 10))).height == 0
        assert ps.filter((pl.col("season") == 2024) & (pl.col("week") == 9)).height > 0              # the past is untouched
        sc = ds._raw("schedules").filter((pl.col("season") == 2024) & (pl.col("week") >= 10))
        assert sc["home_score"].null_count() == sc.height and sc["spread_line"].null_count() < sc.height   # scores hidden, lines kept
        assert ds._raw("snap_counts").filter((pl.col("season") == 2025)).height == 0
    assert ds._raw is real


def test_simulation_is_bit_reproducible():
    runs = []
    for _ in range(2):
        m, _ = simulate_season([2024], 60, train_end=2023, allow_test=True)
        runs.append(m.select("week", "team", "player_id", "sim").sort("week", "team", "player_id")["sim"].to_numpy())
    assert np.array_equal(runs[0], runs[1], equal_nan=True)
