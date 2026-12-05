"""Conformal intervals on synthetic streams with known behaviour."""
import numpy as np
import pytest

from nflml.eval.conformal import aci, coverage_by_group, cqr_adjust, static_intervals, static_quantile


def test_static_conformal_covers_on_exchangeable_data():
    rng = np.random.default_rng(0)
    cal = np.abs(rng.normal(size=2000))
    y = rng.normal(size=20000)
    r = static_intervals(y, np.zeros_like(y), np.ones_like(y), cal, alpha=0.2)
    assert r["coverage"] == pytest.approx(0.8, abs=0.015)


def test_aci_restores_coverage_after_a_scale_shift_where_static_fails():
    rng = np.random.default_rng(1)
    n = 6000
    scale_true = np.where(np.arange(n) < n // 3, 1.0, 2.2)      # the error scale more than doubles part-way through (a scoring-environment shift)
    y = rng.normal(size=n) * scale_true
    mu, sc = np.zeros(n), np.ones(n)
    cal = np.abs(rng.normal(size=1000))                          # calibrated on the old regime
    st = static_intervals(y, mu, sc, cal, 0.2)
    ad = aci(y, mu, sc, cal, alpha=0.2, gamma=0.02)
    late = slice(n // 3 + 1500, n)
    assert st["covered"][late].mean() < 0.6                      # static intervals badly under-cover after the shift
    assert ad["covered"][late].mean() == pytest.approx(0.8, abs=0.04)
    assert ad["coverage"] == pytest.approx(0.8, abs=0.03)        # long-run coverage near nominal


def test_aci_alpha_moves_toward_wider_intervals_after_misses():
    rng = np.random.default_rng(2)
    y = rng.normal(size=500) * 3.0
    r = aci(y, np.zeros(500), np.ones(500), np.abs(rng.normal(size=300)), alpha=0.1, gamma=0.05)
    assert r["alpha_trace"][-1] < r["alpha_trace"][0]            # many misses push alpha_t down, so intervals widen


def test_cqr_gives_nominal_coverage_even_with_badly_calibrated_quantiles():
    rng = np.random.default_rng(3)
    cal_n, n = 3000, 20000
    y_cal, y = rng.normal(size=cal_n), rng.normal(size=n)
    # quantile estimates that are far too narrow (+/- 0.3 instead of +/- 1.28)
    r = cqr_adjust(np.full(cal_n, -0.3), np.full(cal_n, 0.3), y_cal, np.full(n, -0.3), np.full(n, 0.3), alpha=0.2)
    cov = np.mean((y >= r["lo"]) & (y <= r["hi"]))
    assert cov == pytest.approx(0.8, abs=0.015) and r["margin"] > 0.9


def test_helpers():
    assert static_quantile(np.arange(1, 11), 0.2) == 9 or static_quantile(np.arange(1, 11), 0.2) == 10
    assert static_quantile(np.arange(1, 4), 0.01) == float("inf")      # too few calibration points for that level
    assert coverage_by_group(np.array([1, 0, 1, 1]), np.array([2024, 2024, 2025, 2025])) == {"2024": 0.5, "2025": 1.0}
