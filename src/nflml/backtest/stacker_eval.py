"""Walk-forward evaluation of stacker designs on the saved out-of-sample simulator predictions (2022-2026).

Selection rule (fixed before looking at 2026): lowest mean MAE over held-out 2024 and 2025 among designs A-D;
2026 is then reported as confirmation. Training for season s uses only seasons < s.
"""
import json
from datetime import datetime

import lightgbm as lgb
import numpy as np
import polars as pl

from nflml.backtest.decisions import evaluate_decisions
from nflml.config import settings
from nflml.eval.metrics import mae, mean_spearman, paired_bootstrap_mae, rmse
from nflml.models.stacker import StackerV1
from nflml.tracking.provenance import stamp

SELECT, CONFIRM = [2024, 2025], [2026]


def _lin(cols):
    def run(tr, te):
        out = np.full(te.height, np.nan)
        for p in ("QB", "RB", "WR"):
            a, i = tr.filter(pl.col("position") == p), (te["position"] == p).to_numpy()
            X = np.column_stack([np.ones(a.height)] + [a[c].to_numpy() for c in cols])
            w = np.linalg.lstsq(X, a["ppr_points"].to_numpy(), rcond=None)[0]
            out[i] = np.column_stack([np.ones(i.sum())] + [te[c].to_numpy()[i] for c in cols]) @ w
        return out
    return run


def _gbm(cols):
    def run(tr, te):
        m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.03, num_leaves=8, min_child_samples=80, subsample=0.8,
                              subsample_freq=1, reg_lambda=10, verbose=-1, random_state=0)
        m.fit(tr.select(cols).to_numpy(), tr["ppr_points"].to_numpy())
        return m.predict(te.select(cols).to_numpy())
    return run


DESIGNS = {
    "A_lin_sim_ecr": _lin(["sim", "ecr_wf"]),
    "B_lin_sim_ecr_l0_vegas": _lin(["sim", "ecr_wf", "l0", "vegas_naive"]),
    "C_gbm": None,  # filled below (needs pos code)
    "D_lin_sim_ecr_rank_l0": _lin(["sim", "ecr_wf", "ecr_rank", "l0"]),
}


def run_stacker_eval() -> dict:
    ev = pl.read_parquet(settings.data_dir / "predictions" / "ev_2022_2026.parquet").with_columns(
        pl.col("position").replace_strict({"QB": 0, "RB": 1, "WR": 2}).alias("pc"))
    gbm = _gbm(["sim", "ecr_wf", "l0", "vegas_naive", "ecr_rank", "pc", "implied_pts", "team_spread"])
    designs = {**DESIGNS, "C_gbm": gbm}
    preds = {d: [] for d in designs}
    for s in SELECT + CONFIRM:
        tr, te = ev.filter(pl.col("season") < s), ev.filter(pl.col("season") == s)
        for d, f in designs.items():
            preds[d].append(te.with_columns(pl.Series("stacker", f(tr, te))))
    table, per = {}, {}
    for d, parts in preds.items():
        e = pl.concat(parts)
        per[d] = {s: mae(g["ppr_points"].to_numpy(), g["stacker"].to_numpy()) for (s,), g in e.group_by("season")}
        table[d] = {"select_mean_mae": float(np.mean([per[d][s] for s in SELECT])), "mae_by_season": {int(k): v for k, v in sorted(per[d].items())}}
    chosen = min(table, key=lambda d: table[d]["select_mean_mae"])
    # final frame: chosen design's walk-forward predictions on 2024-2026 next to every comparator
    e = pl.concat(preds[chosen]).rename({"stacker": "stack_v1"})
    e = e.with_columns(pl.Series("stack_v1", e["stack_v1"]))
    y = e["ppr_points"].to_numpy()
    cols = ["l0", "vegas_naive", "ecr_wf", "sim", "stack_wf", "stack_v1"]
    board = {c: {"mae": mae(y, e[c].to_numpy()), "rmse": rmse(y, e[c].to_numpy()), "spearman": mean_spearman(e, c)} for c in cols}
    pairs = [("stack_v1", "ecr_wf"), ("stack_v1", "stack_wf"), ("stack_v1", "sim"), ("stack_v1", "l0")]
    out = {**stamp(), "exploratory": True, "selection_rule": "lowest mean MAE on 2024-2025", "chosen": chosen, "designs": table,
           "n_rows": e.height, "seasons": SELECT + CONFIRM, "leaderboard": board,
           "mae_diff_ci95": {f"{a}_minus_{b}": paired_bootstrap_mae(e, a, b) for a, b in pairs},
           "confirm_2026": {c: mae(g["ppr_points"].to_numpy(), g[c].to_numpy()) for c in cols for g in [e.filter(pl.col("season") == 2026)]},
           "decisions": evaluate_decisions(e.with_columns(pl.col("stack_v1").alias("_f")), None, SELECT + CONFIRM,
                                            forecasters=["ecr_wf", "stack_v1", "stack_wf", "sim"], baseline="ecr_wf")}
    (settings.data_dir / "runs" / f"stacker_eval_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float))
    # fit the production stacker on all saved out-of-sample predictions
    return out
