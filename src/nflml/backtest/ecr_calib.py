"""Diagnostic: how much of ECR's higher MAE is just a stale rank-to-points curve? (exploratory, not pre-registered)"""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.dataset import attach_ecr, build_dataset
from nflml.backtest.runner import ECR_CURVE, TRAIN
from nflml.config import settings
from nflml.eval.metrics import mae, mean_spearman
from nflml.models.baselines import fit_ecr_curve, fit_vegas, predict_ecr, predict_vegas
from nflml.tracking.provenance import stamp

SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]


def run_ecr_calib() -> dict:
    df = attach_ecr(build_dataset())
    vegas = fit_vegas(df.filter(pl.col("season").is_in(list(TRAIN))))
    df = df.with_columns(predict_vegas(df, vegas), predict_ecr(df, fit_ecr_curve(df.filter(pl.col("season").is_in(ECR_CURVE)))))
    wf = []
    for s in SEASONS:
        prior = df.filter((pl.col("season") >= 2020) & (pl.col("season") < s)).drop_nulls("ecr_rank")
        curves = fit_ecr_curve(prior)  # expanding window: only earlier seasons
        part = df.filter(pl.col("season") == s)
        wf.append(part.with_columns(predict_ecr(part, curves).alias("ecr_wf")))
    df = pl.concat(wf).drop_nulls(["ecr", "ecr_wf", "l0", "vegas_naive", "ppr_points"])
    out = {**stamp(), "per_season": {}}
    for s in SEASONS:
        g = df.filter(pl.col("season") == s)
        y = g["ppr_points"].to_numpy()
        out["per_season"][s] = {"n": g.height, **{c: mae(y, g[c].to_numpy()) for c in ("l0", "vegas_naive", "ecr", "ecr_wf")},
                                "ecr_bias": float((g["ecr"] - g["ppr_points"]).mean()), "ecr_wf_bias": float((g["ecr_wf"] - g["ppr_points"]).mean()),
                                "spearman_ecr": mean_spearman(g, "ecr"), "spearman_l0": mean_spearman(g, "l0")}
    test = df.filter(pl.col("season") >= 2022)
    y = test["ppr_points"].to_numpy()
    out["pooled_2022_2026"] = {"n": test.height, **{c: mae(y, test[c].to_numpy()) for c in ("l0", "vegas_naive", "ecr", "ecr_wf")}}
    (settings.data_dir / "runs" / f"ecr_calib_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def run_paired_calib() -> dict:
    """Exploratory post-hoc: paired comparison of the frozen simulator vs a walk-forward-calibrated ECR on 2022-2026.

    Persists row-level predictions so later analyses do not require re-simulation.
    """
    from nflml.backtest.stack import validation_frame
    from nflml.eval.metrics import paired_bootstrap_mae, rmse

    seasons = [2022, 2023, 2024, 2025, 2026]
    df, ev, _ = validation_frame(1000, False, seasons=seasons, train_end=2021, allow_test=True)
    parts = []
    for s in seasons:
        curves = fit_ecr_curve(df.filter((pl.col("season") >= 2020) & (pl.col("season") < s)).drop_nulls("ecr_rank"))
        part = ev.filter(pl.col("season") == s)
        parts.append(part.with_columns(predict_ecr(part, curves).alias("ecr_wf")))
    ev = pl.concat(parts).drop_nulls("ecr_wf").with_columns(
        ((pl.col("sim") + pl.col("ecr_wf")) / 2).alias("stack_wf"),
        ((pl.col("vegas_naive") + pl.col("ecr_wf")) / 2).alias("ecr_wf_vegas"),
    )
    pdir = settings.data_dir / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    ev.drop("_i").write_parquet(pdir / "ev_2022_2026.parquet")
    y = ev["ppr_points"].to_numpy()
    cols = ["l0", "vegas_naive", "ecr", "ecr_wf", "sim", "stack_5050", "stack_wf", "ecr_wf_vegas"]
    board = {c: {"mae": mae(y, ev[c].to_numpy()), "rmse": rmse(y, ev[c].to_numpy()), "spearman": mean_spearman(ev, c)} for c in cols}
    pairs = [("sim", "ecr_wf"), ("sim", "ecr"), ("stack_wf", "ecr_wf"), ("stack_wf", "sim"), ("stack_wf", "ecr_wf_vegas"), ("ecr_wf", "l0"), ("sim", "l0")]
    out = {**stamp(), "exploratory": True, "seasons": seasons, "n_rows": ev.height, "leaderboard": board,
           "mae_diff_ci95": {f"{a}_minus_{b}": paired_bootstrap_mae(ev, a, b) for a, b in pairs},
           "per_season_mae": {s: {c: mae(g["ppr_points"].to_numpy(), g[c].to_numpy()) for c in ("l0", "ecr", "ecr_wf", "sim", "stack_wf")} for (s,), g in ev.group_by("season")}}
    (settings.data_dir / "runs" / f"paired_calib_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float))
    return out
