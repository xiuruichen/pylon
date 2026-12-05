"""Stacker v1: per-position linear combination of simulator, calibrated consensus, consensus rank and rolling form.

Selected by a pre-specified rule (lowest mean walk-forward MAE on 2024-2025 among four designs; see
backtest/stacker_eval.py), then confirmed on 2026. Trained only on earlier seasons' out-of-sample predictions.
"""
import numpy as np
import polars as pl

FEATURES = ["sim", "ecr_wf", "ecr_rank", "l0"]
POS = {"QB": 0, "RB": 1, "WR": 2}


class StackerV1:
    def fit(self, df: pl.DataFrame) -> "StackerV1":
        d = df.drop_nulls([*FEATURES, "ppr_points"])
        self.w = {}
        for p in POS:
            g = d.filter(pl.col("position") == p)
            X = np.column_stack([np.ones(g.height)] + [g[c].to_numpy() for c in FEATURES])
            self.w[p] = np.linalg.lstsq(X, g["ppr_points"].to_numpy(), rcond=None)[0]
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        out = np.full(df.height, np.nan)
        pos = df["position"].to_numpy()
        for p, w in self.w.items():
            i = pos == p
            X = np.column_stack([np.ones(i.sum())] + [df[c].to_numpy()[i].astype(float) for c in FEATURES])
            out[i] = X @ w
        return out
