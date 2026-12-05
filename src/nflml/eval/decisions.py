"""Decision-quality metrics: pairwise start/sit accuracy, block bootstrap by week."""
import numpy as np
import polars as pl


def pairwise_by_week(df: pl.DataFrame, pred: str, actual: str = "ppr_points", min_gap: float = 0.0) -> dict:
    """{(season, week): (correct, n)} over within-position pairs whose actual points differ by > min_gap."""
    out = {}
    for (pos, season, week), g in df.group_by("position", "season", "week"):
        f, y = g[pred].to_numpy(), g[actual].to_numpy()
        iu, ju = np.triu_indices(len(f), 1)
        gap = y[iu] - y[ju]
        keep = np.abs(gap) > min_gap
        df_ = f[iu] - f[ju]
        correct = np.where(df_ == 0, 0.5, (np.sign(df_) == np.sign(gap)).astype(float))[keep]
        c, n = out.get((season, week), (0.0, 0))
        out[(season, week)] = (c + correct.sum(), n + keep.sum())
    return out


def accuracy(by_week: dict) -> float:
    c = sum(v[0] for v in by_week.values()); n = sum(v[1] for v in by_week.values())
    return c / n


def paired_boot_acc(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    keys = sorted(a)
    ca, na = np.array([a[k][0] for k in keys]), np.array([a[k][1] for k in keys])
    cb = np.array([b[k][0] for k in keys])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), (n_boot, len(keys)))
    d = ca[idx].sum(1) / na[idx].sum(1) - cb[idx].sum(1) / na[idx].sum(1)
    return float(ca.sum() / na.sum() - cb.sum() / na.sum()), float(np.quantile(d, .025)), float(np.quantile(d, .975))
