"""Same inputs, same seed -> bit-identical simulation (this failed once: a draw array came from an unordered group_by)."""
import numpy as np
import pytest

from nflml.backtest.sim_ladder import simulate_season
from nflml.config import settings

pytestmark = pytest.mark.skipif(not (settings.raw_dir / "snap_counts.parquet").exists(), reason="needs ingested data")


def test_simulation_is_bit_reproducible():
    runs = []
    for _ in range(2):
        m, _ = simulate_season([2024], 60, train_end=2023, allow_test=True)
        runs.append(m.select("week", "team", "player_id", "sim").sort("week", "team", "player_id")["sim"].to_numpy())
    assert np.array_equal(runs[0], runs[1], equal_nan=True)
