"""Does blending the simulator with consensus beat consensus? Weights fit on 2020 (sim fit through 2019)."""
import json
from datetime import datetime

import numpy as np
import polars as pl
from scipy.optimize import nnls

from nflml.backtest.dataset import attach_ecr, build_dataset
from nflml.backtest.runner import ECR_CURVE, TRAIN, VALIDATION
from nflml.backtest.sim_ladder import simulate_season
from nflml.config import settings
from nflml.eval.calibration import coverage, crps_empirical, randomized_pit
from nflml.eval.metrics import mae, mean_spearman, paired_bootstrap_mae, rmse
from nflml.models.baselines import fit_ecr_curve, fit_vegas, predict_ecr, predict_vegas
from nflml.tracking.provenance import stamp

COMPONENTS = ["sim", "ecr", "vegas_naive", "l0"]


def _frame(df: pl.DataFrame, meta: pl.DataFrame, season) -> pl.DataFrame:
    seasons = [season] if isinstance(season, int) else list(season)
    m = meta.with_row_index("_i").select("season", "week", "player_id", "team", "sim", "_i")
    ev = df.filter(pl.col("season").is_in(seasons)).join(m, on=["season", "week", "player_id", "team"], how="inner")
    ev = ev.drop_nulls([*COMPONENTS, "ppr_points"])
    assert ev.select("season", "week", "player_id").is_duplicated().sum() == 0
    return ev


def validation_frame(n_sims: int = 1000, use_usage: bool = False, seasons: list[int] | None = None,
                     train_end: int = 2020, allow_test: bool = False):
    """Validation-2021 rows with every forecaster (baselines, simulator, and blends) plus the simulator meta."""
    df = attach_ecr(build_dataset())
    vegas = fit_vegas(df.filter(pl.col("season").is_in(list(TRAIN))))
    curves = fit_ecr_curve(df.filter(pl.col("season").is_in(ECR_CURVE)))
    df = df.with_columns(predict_vegas(df, vegas), predict_ecr(df, curves))
    seasons = seasons or VALIDATION
    m21, _ = simulate_season(seasons, n_sims, train_end=train_end, use_usage=use_usage, allow_test=allow_test)
    ev = _frame(df, m21, seasons)
    ev = ev.with_columns(
        ((pl.col("sim") + pl.col("ecr")) / 2).alias("stack_5050"),
        ((pl.col("ecr") + pl.col("vegas_naive")) / 2).alias("ecr_vegas_5050"),
        ((pl.col("ecr") + pl.col("l0")) / 2).alias("ecr_l0_5050"),
        ((pl.col("ecr") + pl.col("xfp_rung")) / 2).alias("ecr_xfp_5050"),
    )
    return df, ev, m21


def run_stack(n_sims: int = 1000, use_usage: bool = False) -> dict:
    df, ev, m21 = validation_frame(n_sims, use_usage)
    # blend weights fit on 2020 (simulator fit through 2019), applied to 2021
    m20, _ = simulate_season([2020], 500, train_end=2019, use_usage=use_usage)
    tune = _frame(df, m20, 2020)
    w, _ = nnls(tune.select(COMPONENTS).to_numpy(), tune["ppr_points"].to_numpy())
    ev = ev.with_columns(pl.Series("stack_fitted", ev.select(COMPONENTS).to_numpy() @ w))
    y = ev["ppr_points"].to_numpy()
    cols = ["l0", "vegas_naive", "ecr", "sim", "stack_5050", "stack_fitted", "ecr_vegas_5050", "ecr_l0_5050", "ecr_xfp_5050"]
    board = {c: {"mae": mae(y, ev[c].to_numpy()), "rmse": rmse(y, ev[c].to_numpy()), "spearman": mean_spearman(ev, c)} for c in cols}
    pairs = [("stack_5050", "ecr"), ("stack_fitted", "ecr"), ("stack_5050", "sim"), ("sim", "ecr"),
             ("stack_5050", "ecr_vegas_5050"), ("stack_5050", "ecr_l0_5050"), ("stack_5050", "ecr_xfp_5050")]
    boot = {f"{a}_minus_{b}": paired_bootstrap_mae(ev, a, b) for a, b in pairs}
    bias = {pos[0]: {c: float((g[c] - g["ppr_points"]).mean()) for c in ("ecr", "sim", "vegas_naive", "l0")} for pos, g in ev.group_by("position")}

    samp = m21.samples[:, ev["_i"].to_numpy()]
    rng = np.random.default_rng(0)
    dist = {}
    for name, target in (("sim", ev["sim"].to_numpy()), ("stack_5050", ev["stack_5050"].to_numpy())):
        shifted = samp + (target - ev["sim"].to_numpy())[None, :]
        pit = randomized_pit(shifted, y, rng)
        dist[name] = {"crps": float(crps_empirical(shifted, y).mean()), "cov50": coverage(pit, .5), "cov80": coverage(pit, .8), "cov95": coverage(pit, .95)}
    out = {**stamp(), "use_usage": use_usage, "weights_fit_on_2020": dict(zip(COMPONENTS, [float(x) for x in w])),
           "n_rows": ev.height, "leaderboard": board, "mae_diff_ci95": boot, "mean_bias_by_position": bias, "distribution": dist}
    d = settings.data_dir / "runs"
    (d / f"stack_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float))
    return out
