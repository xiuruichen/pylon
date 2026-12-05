"""The significance and conformal-drift helpers of the game evaluation, on synthetic data (no data directory needed)."""
import numpy as np
import polars as pl

from nflml.backtest.games_eval import conformal_drift, significance


def fake_cat(n=600, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n) + 1.0
    def block(shift):
        return {m: base + shift + rng.normal(size=n) * 0.2 for m in ("logloss", "margin_crps", "total_crps")}
    return {"vegas": {m: base for m in ("logloss", "margin_crps", "total_crps")}, "worse": block(0.3), "noise": block(0.02)}


def test_significance_marks_a_clearly_worse_model_and_finds_no_winner():
    t = significance(fake_cat(), "vegas")
    for metric, r in t.items():
        assert r["dm"]["worse"]["mean_diff"] > 0.25 and r["dm"]["worse"]["p_bh"] < 1e-6
        assert r["spa"]["p_consistent"] > 0.5                 # nothing beats the benchmark
        assert set(r["dm"]) == {"worse", "noise"}


def test_conformal_drift_reports_static_and_adaptive_coverage_per_season():
    rng = np.random.default_rng(1)
    seasons = np.repeat([2018, 2019, 2020, 2021], 250)
    sd = np.full(seasons.size, 13.0)
    y = rng.normal(size=seasons.size) * np.where(seasons >= 2020, 20.0, 13.0)     # error scale jumps in 2020
    res = {"meta": pl.DataFrame({"season": seasons}), "margin": y, "preds": {"vegas": {"mu": np.zeros(seasons.size), "sd": sd}}}
    out = conformal_drift(res)["vegas"]
    assert set(out["static"]["by_season"]) == {"2019", "2020", "2021"}
    assert out["static"]["by_season"]["2021"] < 0.7           # static intervals under-cover after the shift
    assert out["aci"]["by_season"]["2021"] > out["static"]["by_season"]["2021"]
