"""Tune simulator priors on 2019-2020 only (fit <= 2018). Validation 2021 and test 2022+ are never touched."""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.dataset import build_dataset
from nflml.backtest.sim_ladder import simulate_season
from nflml.config import settings
from nflml.tracking.provenance import stamp
from nflml.eval.metrics import mae, mean_spearman
from nflml.models.sim import player_engine as pe

TUNE_SEASONS = [2019, 2020]
TRAIN_END = 2018


def score(half_life: float, k_shrink: float, sigma: float = 0.12, n_sims: int = 200) -> dict:
    pe.N_EFF, pe.K_SHRINK, pe.SIGMA_SHOCK = 1.33 * half_life, k_shrink, sigma
    meta, _ = simulate_season(TUNE_SEASONS, n_sims, train_end=TRAIN_END, half_life=half_life)
    ev = build_dataset().filter(pl.col("season").is_in(TUNE_SEASONS)).join(
        meta.select("season", "week", "player_id", "team", "sim"), on=["season", "week", "player_id", "team"], how="inner"
    ).drop_nulls(["sim", "l0", "ppr_points"])
    y = ev["ppr_points"].to_numpy()
    return {"half_life": half_life, "k_shrink": k_shrink, "sigma": sigma, "n": ev.height,
            "mae": mae(y, ev["sim"].to_numpy()), "spearman": mean_spearman(ev, "sim"),
            "l0_mae": mae(y, ev["l0"].to_numpy()), "l0_spearman": mean_spearman(ev, "l0")}


def run_tuning() -> dict:
    results = [score(hl, 5.0) for hl in (3.0, 6.0, 10.0)]
    best_hl = min(results, key=lambda r: r["mae"] - r["spearman"])["half_life"]
    results += [score(best_hl, k) for k in (2.0, 10.0)]
    best = min(results, key=lambda r: r["mae"] - r["spearman"])
    results += [score(best["half_life"], best["k_shrink"], s) for s in (0.06, 0.2)]
    best = min(results, key=lambda r: r["mae"] - r["spearman"])
    out = {**stamp(), "tuned_on": TUNE_SEASONS, "fit_through": TRAIN_END, "results": results, "best": best}
    d = settings.data_dir / "runs"
    (d / f"tune_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float))
    return out
