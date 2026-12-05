"""Rosters and their features for team-games at/before a cutoff must not change when later data is scrambled."""
import numpy as np
import polars as pl
import pytest

from nflml.backtest import dataset as ds, player_dataset as pd_, rosters as ros
from nflml.backtest.team_dataset import team_game_table
from nflml.config import settings

CUT = (2021, 10)
pytestmark = pytest.mark.skipif(not (settings.raw_dir / "snap_counts.parquet").exists(), reason="run ingest first")


def _after(df):
    return (pl.col("season") > CUT[0]) | ((pl.col("season") == CUT[0]) & (pl.col("week") >= CUT[1]))


def test_rosters_ignore_future(monkeypatch):
    tg = team_game_table()
    base = ros.build_rosters(pd_.player_game_table(3.0), tg, [2021])
    real_raw, rng = ds._raw, np.random.default_rng(1)

    def perturbed(name):
        d = real_raw(name)
        if name not in ("player_stats", "snap_counts", "team_stats"):
            return d
        d = d.with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
        mask = d.select(_after(d).alias("m"))["m"].to_numpy()
        cols = []
        for c, t in d.schema.items():
            if t.is_numeric() and c not in ("season", "week"):
                v = d[c].to_numpy().astype(float)
                v[mask] = v[mask] * rng.uniform(0, 5, mask.sum()) + rng.uniform(0, 30, mask.sum())
                cols.append(pl.Series(c, v).fill_nan(None))
        return d.with_columns(cols)

    for mod in (ds, pd_, ros):
        monkeypatch.setattr(mod, "_raw", perturbed)
    pert = ros.build_rosters(pd_.player_game_table(3.0), tg, [2021])
    key = ["season", "week", "team", "player_id"]
    early = lambda d: d.filter(pl.col("week") <= CUT[1]).sort(key)
    a, b = early(base), early(pert)
    assert a.height == b.height > 3000
    assert a["player_id"].to_list() == b["player_id"].to_list()
    for f in ["tgt_share_prior", "tgt_share_h8_prior", "carry_share_prior", "snap_prior", "tgt_pg_prior", "p_active", "n_app", "tgt_rank", "tgt_share_rel"]:
        x, y = a[f].fill_null(-9.0).to_numpy(), b[f].fill_null(-9.0).to_numpy()
        assert np.array_equal(x, y), f"leak in roster feature {f}"
