"""Walk-forward ladder backtest. Test seasons stay locked unless final=True."""
import json
import subprocess
from datetime import datetime, timezone

import polars as pl

from nflml.backtest.dataset import attach_ecr, build_dataset
from nflml.config import settings
from nflml.eval.metrics import mae, mean_spearman, paired_bootstrap_mae, rmse
from nflml.models.baselines import fit_ecr_curve, fit_vegas, predict_ecr, predict_vegas

TRAIN = range(2013, 2020)  # 2012 is warmup history only
ECR_CURVE = [2020]
VALIDATION = [2021]
TEST = [2022, 2023, 2024, 2025]
RUNGS = ["l0", "xfp_rung", "vegas_naive", "ecr"]


def run_ladder(final: bool = False, force: bool = False) -> dict:
    runs = settings.data_dir / "runs"
    if final and not force and list(runs.glob("ladder_TEST_*.json")):
        raise RuntimeError("TEST split already run; it is locked. Pass force=True only to deliberately re-run.")
    df = attach_ecr(build_dataset())
    vegas = fit_vegas(df.filter(pl.col("season").is_in(list(TRAIN))))
    curves = fit_ecr_curve(df.filter(pl.col("season").is_in(ECR_CURVE)))
    df = df.with_columns(predict_vegas(df, vegas), predict_ecr(df, curves))
    seasons = TEST if final else VALIDATION
    ev = df.filter(pl.col("season").is_in(seasons)).drop_nulls([*RUNGS, "ppr_points"])
    ev = ev.with_columns(
        pl.when(pl.col("week") <= 3).then(pl.lit("w1-3"))
        .when(pl.col("week") == 18).then(pl.lit("w18")).otherwise(pl.lit("w4-17")).alias("bucket")
    )
    y = ev["ppr_points"].to_numpy()
    board = {
        r: {
            "mae": mae(y, ev[r].to_numpy()),
            "rmse": rmse(y, ev[r].to_numpy()),
            "spearman": mean_spearman(ev, r),
        }
        for r in RUNGS
    }
    boot = {
        f"{r}_minus_ecr": paired_bootstrap_mae(ev, r, "ecr") for r in RUNGS if r != "ecr"
    }
    try:
        git_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src", "tests"], capture_output=True, text=True).stdout.strip())
    except Exception:
        git_sha, dirty = "unknown", True
    manifest = settings.raw_dir / "manifest.json"
    result = {
        "git_sha": git_sha,
        "git_dirty": dirty,
        "data_sha256": {k: v["sha256"] for k, v in json.loads(manifest.read_text()).items()} if manifest.exists() else {},
        "run_at": datetime.now(timezone.utc).isoformat(),
        "split": "TEST" if final else "VALIDATION",
        "seasons": seasons,
        "n_rows": ev.height,
        "leaderboard": board,
        "mae_diff_vs_ecr_ci95": boot,
        "by_position_mae": {
            pos[0]: {r: mae(g["ppr_points"].to_numpy(), g[r].to_numpy()) for r in RUNGS}
            for pos, g in ev.group_by("position")
        },
    }
    out = settings.data_dir / "runs"
    out.mkdir(parents=True, exist_ok=True)
    tag = "TEST" if final else "validation"
    (out / f"ladder_{tag}_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(result, indent=2))
    return result
