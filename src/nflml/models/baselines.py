"""Ladder rungs 0-3. Parameters are fit on TRAIN seasons only; features are point-in-time."""
from dataclasses import dataclass

import numpy as np
import polars as pl

LEAGUE_IMPLIED = 22.5


@dataclass
class Linear:
    coef: np.ndarray

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.coef


def _ols(X: np.ndarray, y: np.ndarray) -> Linear:
    return Linear(np.linalg.lstsq(X, y, rcond=None)[0])


def _vegas_X(df: pl.DataFrame) -> np.ndarray:
    l0 = df["l0"].to_numpy()
    dev = df["implied_pts"].to_numpy() - LEAGUE_IMPLIED
    return np.column_stack([np.ones_like(l0), l0, dev, l0 * dev])


def fit_vegas(train: pl.DataFrame) -> dict[str, Linear]:
    """Rung 2: per-position OLS of points on prior EWMA, Vegas implied points, and their product."""
    t = train.drop_nulls(["l0", "implied_pts"])
    return {
        pos: _ols(_vegas_X(g), g["ppr_points"].to_numpy())
        for pos, g in t.group_by("position", maintain_order=True)
        for pos in [pos[0]]
    }


def predict_vegas(df: pl.DataFrame, models: dict[str, Linear]) -> pl.Series:
    out = np.full(df.height, np.nan)
    pos = df["position"].to_numpy()
    X = _vegas_X(df)
    for p, m in models.items():
        idx = pos == p
        out[idx] = m.predict(X[idx])
    return pl.Series("vegas_naive", out).fill_nan(None)


def fit_ecr_curve(train: pl.DataFrame) -> dict[str, Linear]:
    """Rung 3 helper: per-position map from ECR rank to expected points, ppr ~ a + b*log(rank)."""
    t = train.drop_nulls(["ecr_rank"])
    return {
        pos[0]: _ols(
            np.column_stack([np.ones(g.height), np.log(g["ecr_rank"].to_numpy())]),
            g["ppr_points"].to_numpy(),
        )
        for pos, g in t.group_by("position", maintain_order=True)
    }


def predict_ecr(df: pl.DataFrame, curves: dict[str, Linear]) -> pl.Series:
    out = np.full(df.height, np.nan)
    pos = df["position"].to_numpy()
    rank = df["ecr_rank"].to_numpy()
    for p, m in curves.items():
        idx = (pos == p) & ~np.isnan(rank)
        out[idx] = m.predict(np.column_stack([np.ones(idx.sum()), np.log(rank[idx])]))
    return pl.Series("ecr", np.clip(out, 0, None)).fill_nan(None)
