"""Point and rank metrics plus a week-clustered paired bootstrap."""
import numpy as np
import polars as pl


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def mean_spearman(df: pl.DataFrame, pred: str, actual: str = "ppr_points") -> float:
    """Spearman per (position, season, week), averaged. Groups under 8 players are skipped."""
    g = df.group_by("position", "season", "week").agg(
        pl.corr(pl.col(pred).rank(), pl.col(actual).rank()).alias("rho"), pl.len().alias("n")
    )
    return float(g.filter(pl.col("n") >= 8)["rho"].drop_nans().drop_nulls().mean())


def paired_bootstrap_mae(
    df: pl.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0, actual: str = "ppr_points"
) -> tuple[float, float, float]:
    """MAE(a) - MAE(b) with a 95% CI, resampling whole (season, week) blocks. Negative => a better."""
    wk = (
        df.with_columns(
            (pl.col(a) - pl.col(actual)).abs().alias("_ea"),
            (pl.col(b) - pl.col(actual)).abs().alias("_eb"),
        )
        .group_by("season", "week")
        .agg(pl.col("_ea").sum().alias("sa"), pl.col("_eb").sum().alias("sb"), pl.len().alias("n"))
    )
    sa, sb, n = (wk[c].to_numpy() for c in ("sa", "sb", "n"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(n_boot, len(n)))
    diffs = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    point = (sa.sum() - sb.sum()) / n.sum()
    return float(point), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))
