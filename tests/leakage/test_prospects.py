"""Prospect features are draft-time only: scrambling every NFL outcome must not change a single feature value."""
import numpy as np
import polars as pl
import pytest

from nflml.config import settings
from nflml.data import prospects as pr
from nflml.models.prospect import ATH, BODY, CAP

pytestmark = pytest.mark.skipif(not (settings.raw_dir / "draft_picks.parquet").exists(), reason="run ingest --tables first")
FEATURES = CAP + BODY + ATH


def test_features_independent_of_outcomes(monkeypatch):
    base = pr.prospect_table()
    real, rng = pr._raw, np.random.default_rng(0)

    def scrambled(name):
        d = real(name)
        if name in ("player_stats", "player_stats_early"):
            return d.with_columns((pl.col("fantasy_points_ppr") * rng.uniform(0, 5, d.height) + 3).alias("fantasy_points_ppr"))
        return d

    monkeypatch.setattr(pr, "_raw", scrambled)
    pert = pr.prospect_table()
    assert base.height == pert.height > 1500
    for f in FEATURES:
        a, b = base[f].cast(pl.Float64).fill_null(-9).to_numpy(), pert[f].cast(pl.Float64).fill_null(-9).to_numpy()
        assert np.array_equal(a, b), f
    assert not np.array_equal(base["y1"].fill_null(-1).to_numpy(), pert["y1"].fill_null(-1).to_numpy())


def test_join_coverage_and_outcome_windows():
    t = pr.prospect_table()
    assert t.height > 1700 and set(t["position"].unique()) == {"QB", "RB", "WR"}
    assert t.filter(pl.col("cls") <= 2025)["no_combine"].mean() < 0.25            # most have a combine row
    assert t.filter(pl.col("player_id").is_not_null()).height / t.height > 0.9     # id crosswalk coverage
    assert t.filter(pl.col("cls") == 2026)["y1"].null_count() == t.filter(pl.col("cls") == 2026).height  # incomplete rookie year
    assert t.filter(pl.col("cls") == 2025)["y2"].null_count() == t.filter(pl.col("cls") == 2025).height  # second year not played
    assert (t.drop_nulls("y1")["y1"] >= -5).all()
