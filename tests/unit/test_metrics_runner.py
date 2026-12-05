import numpy as np
import polars as pl
import pytest

from nflml.backtest import runner
from nflml.eval.metrics import mae, mean_spearman, paired_bootstrap_mae, rmse


def _frame(n=40, weeks=6, seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for w in range(1, weeks + 1):
        y = rng.normal(10, 4, n)
        rows.append(pl.DataFrame({"season": 2021, "week": w, "position": "WR", "ppr_points": y,
                                  "good": y + rng.normal(0, 1, n), "bad": rng.normal(10, 4, n)}))
    return pl.concat(rows)


def test_basic_metrics():
    y = np.array([1.0, 3.0]); p = np.array([2.0, 5.0])
    assert mae(y, p) == 1.5 and rmse(y, p) == pytest.approx(np.sqrt(2.5))


def test_spearman_perfect_and_noise():
    df = _frame()
    assert mean_spearman(df.with_columns(pl.col("ppr_points").alias("p")), "p") == pytest.approx(1.0)
    assert mean_spearman(df, "good") > 0.8 > abs(mean_spearman(df, "bad"))


def test_bootstrap_sign_and_ci():
    df = _frame(weeks=12)
    d, lo, hi = paired_bootstrap_mae(df, "good", "bad")
    assert d < 0 and hi < 0 and lo <= d <= hi  # good beats bad, CI excludes 0


def test_splits_are_disjoint_and_ordered():
    seqs = [set(runner.TRAIN), set(runner.ECR_CURVE), set(runner.VALIDATION), set(runner.TEST)]
    assert sum(len(s) for s in seqs) == len(set().union(*seqs))
    assert max(runner.TRAIN) < min(runner.ECR_CURVE) < min(runner.VALIDATION) < min(runner.TEST)


def test_final_is_locked_after_first_run(tmp_path, monkeypatch):
    monkeypatch.setattr(runner.settings, "data_dir", tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "ladder_TEST_20250101_000000.json").write_text("{}")
    with pytest.raises(RuntimeError, match="locked"):
        runner.run_ladder(final=True)
