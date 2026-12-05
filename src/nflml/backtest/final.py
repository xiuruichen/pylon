"""One-shot evaluation of the pre-registered config on the locked 2022-2025 test seasons.

Refuses to run unless: the working tree is clean, configs/preregistration.json is unmodified vs HEAD, and no
final run has been recorded. The frozen config fixes fit_through=2021 (no refit during the test years).
"""
import hashlib
import json
import subprocess
from datetime import datetime

import polars as pl

from nflml.backtest.decisions import evaluate_decisions
from nflml.backtest.stack import validation_frame
from nflml.config import ROOT, settings
from nflml.eval.metrics import mae, mean_spearman, paired_bootstrap_mae, rmse
from nflml.tracking.provenance import stamp

PREREG = ROOT / "configs" / "preregistration.json"
LOCK = settings.data_dir / "runs" / "FINAL_TEST.lock"
RESULT_COPY = ROOT / "docs" / "results" / "final_test_2022_2025.json"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()


def run_final(force: bool = False, config: str | None = None) -> dict:
    prereg = ROOT / config if config else PREREG
    lock = LOCK if not config else LOCK.with_name(f"FINAL_{prereg.stem}.lock")
    copy = RESULT_COPY if not config else RESULT_COPY.with_name(f"final_{prereg.stem}.json")
    cfg = json.loads(prereg.read_text())
    if lock.exists() and not force:
        raise RuntimeError(f"FINAL test already run ({lock}). It is locked.")
    if _git("status", "--porcelain"):
        raise RuntimeError("Working tree is dirty: commit first so the result ties to a SHA.")
    if _git("diff", "HEAD", "--", str(prereg.relative_to(ROOT))):
        raise RuntimeError("Pre-registration modified after commit.")
    fc = cfg["frozen_choices"]
    seasons = cfg["locked_test_seasons"]
    df, ev, m = validation_frame(fc["n_sims"], fc["usage_model"], seasons=seasons, train_end=fc["fit_through"], allow_test=True)

    forecasts = list(dict.fromkeys([*cfg["headline_forecasts"], *cfg["controls"]]))
    y = ev["ppr_points"].to_numpy()
    board = {c: {"mae": mae(y, ev[c].to_numpy()), "rmse": rmse(y, ev[c].to_numpy()), "spearman": mean_spearman(ev, c)} for c in forecasts}
    boot = {f"{a}_minus_{b}": paired_bootstrap_mae(ev, a, b) for a, b in
            [("sim", "ecr"), ("stack_5050", "ecr"), ("stack_5050", "sim"), ("stack_5050", "ecr_vegas_5050"),
             ("stack_5050", "ecr_l0_5050"), ("stack_5050", "ecr_xfp_5050"), ("sim", "l0"), ("sim", "vegas_naive")]}
    per_season = {s: {c: mae(g["ppr_points"].to_numpy(), g[c].to_numpy()) for c in ("l0", "vegas_naive", "ecr", "sim", "stack_5050")}
                  for (s,), g in ev.group_by("season")}
    out = {**stamp(), "preregistration_sha256": hashlib.sha256(prereg.read_bytes()).hexdigest(), "seasons": seasons,
           "n_rows": ev.height, "leaderboard": board, "mae_diff_ci95": boot, "mae_by_season": per_season,
           "decisions": evaluate_decisions(ev, m, seasons), "run_at": datetime.now().isoformat()}
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(out["run_at"])
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(json.dumps(out, indent=2, default=float))
    (settings.data_dir / "runs" / f"FINAL_TEST_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float))
    return out
