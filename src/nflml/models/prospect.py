"""Prospect model: per-position ridge regression of rookie-year PPR (16-game scale) on draft-time information.

Feature sets (declared up front; the walk-forward comparison does not pick among them after seeing results):
  M0 position mean | M1 draft capital | M2 capital + age + body | M3 capital + athletic testing | M4 everything
Primary hypothesis: M3 and M4 reduce RMSE versus M1 (athleticism adds value beyond draft capital).
"""
import numpy as np
import polars as pl

CAP = ["log_pick"]
BODY = ["age", "ht_in", "wt", "bmi"]
ATH = ["forty", "vertical", "broad_jump", "cone", "shuttle", "bench", "speed_score",
       "forty_missing", "jumps_missing", "agility_missing", "bench_missing", "no_combine"]
SETS = {"M1_capital": CAP, "M2_capital_body": CAP + BODY, "M3_capital_athletic": CAP + ATH, "M4_full": CAP + BODY + ATH}
ALPHA = 20.0


def _matrix(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return np.column_stack([df[c].cast(pl.Float64).to_numpy() for c in cols])


class Ridge:
    """Ridge with training-fold median imputation and standardization (no information from the test fold)."""

    def __init__(self, cols: list[str], alpha: float = ALPHA):
        self.cols, self.alpha = cols, alpha

    def fit(self, df: pl.DataFrame, y: str = "y1") -> "Ridge":
        X = _matrix(df, self.cols)
        self.med = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), self.med, X)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd
        t = df[y].to_numpy().astype(float)
        self.b0 = t.mean()
        self.w = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(Z.shape[1]), Z.T @ (t - self.b0))
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        X = _matrix(df, self.cols)
        X = np.where(np.isnan(X), self.med, X)
        return self.b0 + ((X - self.mu) / self.sd) @ self.w


def walk_forward(t: pl.DataFrame, first_test_class: int = 2008, last_class: int = 2025, y: str = "y1") -> pl.DataFrame:
    """Predict each class c from models trained on classes < c only, per position. Returns one row per prospect."""
    parts = []
    data = t.drop_nulls(y)
    for c in range(first_test_class, last_class + 1):
        te = data.filter(pl.col("cls") == c)
        if te.height == 0:
            continue
        out = te.select("cls", "name", "position", "pick", y)
        preds = {k: np.full(te.height, np.nan) for k in ["M0_mean", *SETS]}
        pos = te["position"].to_numpy()
        for p in ("QB", "RB", "WR"):
            tr, i = data.filter((pl.col("cls") < c) & (pl.col("position") == p)), pos == p
            if i.sum() == 0 or tr.height < 25:
                continue
            preds["M0_mean"][i] = tr[y].mean()
            for k, cols in SETS.items():
                preds[k][i] = Ridge(cols).fit(tr, y).predict(te)[i]
        parts.append(out.with_columns([pl.Series(k, np.clip(v, 0, None)) for k, v in preds.items()]))
    return pl.concat(parts)
