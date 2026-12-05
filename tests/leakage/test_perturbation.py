"""Perturbation test: scramble every observation at/after a cutoff week; predictions for rows at or
before the cutoff must be byte-identical, proving no future information reaches any feature."""
import numpy as np
import polars as pl
import pytest

from nflml.backtest import dataset as ds
from nflml.config import settings

CUT = (2021, 10)
FEATS = ["l0", "xfp_rung", "l0_ewma", "pos_prior"]

pytestmark = pytest.mark.skipif(
    not (settings.raw_dir / "player_stats.parquet").exists(), reason="run ingest first"
)


def _after(df: pl.DataFrame) -> pl.Expr:
    return (pl.col("season") > CUT[0]) | ((pl.col("season") == CUT[0]) & (pl.col("week") >= CUT[1]))


def _scramble(df: pl.DataFrame, rng: np.random.Generator) -> pl.DataFrame:
    num = [c for c, t in df.schema.items() if t.is_numeric() and c not in ("season", "week")]
    mask = df.select(_after(df).alias("m"))["m"].to_numpy()
    cols = []
    for c in num:
        v = df[c].to_numpy().astype(float)
        v[mask] = v[mask] * rng.uniform(0.0, 5.0, mask.sum()) + rng.uniform(0, 50, mask.sum())
        cols.append(pl.Series(c, v).fill_nan(None))
    return df.with_columns(cols)


def test_features_ignore_future(monkeypatch):
    base = ds.build_dataset()
    real_raw = ds._raw
    rng = np.random.default_rng(0)

    def perturbed(name: str) -> pl.DataFrame:
        d = real_raw(name)
        if name in ("player_stats", "ff_opportunity"):
            d = d.with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
            return _scramble(d, rng)
        return d

    monkeypatch.setattr(ds, "_raw", perturbed)
    pert = ds.build_dataset()
    key = ["season", "week", "player_id"]
    before = lambda d: d.filter(
        (pl.col("season") < CUT[0]) | ((pl.col("season") == CUT[0]) & (pl.col("week") <= CUT[1]))
    ).sort(key)
    a, b = before(base), before(pert)
    assert a.height == b.height > 10_000
    for f in FEATS:
        x, y = a[f].fill_null(-999.0).to_numpy(), b[f].fill_null(-999.0).to_numpy()
        assert np.array_equal(x, y), f"leak in feature {f}"
    # sanity: the scramble really changed the future
    fut = base.filter(_after(base)).sort(key)["l0"].to_numpy()
    fut_p = pert.filter(_after(pert)).sort(key)["l0"].to_numpy()
    assert not np.array_equal(np.nan_to_num(fut), np.nan_to_num(fut_p))


@pytest.mark.skipif(not (settings.raw_dir / "ff_rankings.parquet").exists(), reason="run ingest first")
def test_ecr_scraped_before_gameday():
    df = ds.attach_ecr(ds.build_dataset()).drop_nulls("scrape_date")
    assert df.height > 5_000
    assert df.filter(pl.col("scrape_date") >= pl.col("gameday")).height == 0
    assert df.filter((pl.col("gameday") - pl.col("scrape_date")).dt.total_days() > 5).height == 0
