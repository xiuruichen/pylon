import json

import numpy as np
import polars as pl

from nflml.backtest import live_score
from nflml.backtest.walkforward import attach_l0


def test_attach_l0_uses_only_strictly_earlier_games():
    hist = pl.DataFrame({"player_id": ["a", "a", "a"], "k": [202401, 202402, 202403], "l0": [10.0, 20.0, 30.0]}).sort("k")
    rows = pl.DataFrame({"player_id": ["a", "a", "a", "a"], "season": [2024] * 4, "week": [1, 2, 3, 4]})
    out = attach_l0(rows, hist).sort("week")
    # week 1 has no earlier game; week 2 sees week 1's state; the target game's own state is never used
    assert out["l0"].to_list() == [None, 10.0, 20.0, 30.0]


def test_pool_scores_pools_weeks_and_uses_week_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(live_score, "SCORES", tmp_path)
    rng = np.random.default_rng(0)
    for w in (13, 14, 15):
        n = 60
        y = rng.gamma(3, 4, n)
        rows = [{"season": 2026, "week": w, "player_id": f"p{i}", "team": "AAA", "pos": "WR", "played": True, "ppr_points": float(y[i]),
                 "stack_cond": float(y[i] + rng.normal(0, 3)), "ecr_cond": float(y[i] + rng.normal(0, 5)), "sim_cond": float(y[i] + rng.normal(0, 4)),
                 "lo90": float(y[i] - 9), "hi90": float(y[i] + 9), "stack_unc": float(y[i]), "ecr_unc": float(y[i] + 1)} for i in range(n)]
        (tmp_path / f"rows_2026_w{w}_stacker-v2.json").write_text(json.dumps(rows), encoding="utf-8")
    out = live_score.pool_scores(2026, "stacker-v2", (13, 18))
    assert out["weeks_scored"] == 3 and out["weeks"] == [13, 14, 15] and out["conditional_rows"] == 180
    lo, hi = out["mae_diff_ci95"]["stack_minus_consensus"][1:]
    assert lo < out["mae_diff_ci95"]["stack_minus_consensus"][0] < hi and out["mae_diff_ci95"]["stack_minus_consensus"][0] < 0
    assert live_score.pool_scores(2025, "stacker-v2")["weeks_scored"] == 0
