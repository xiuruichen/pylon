"""Statistical tests checked on synthetic data with known answers."""
import numpy as np
import pytest

from nflml.eval.stat_tests import benjamini_hochberg, dm_test, min_detectable_effect, n_required, spa_test, stationary_bootstrap_indices


def test_dm_is_calibrated_under_the_null_and_has_power():
    rng = np.random.default_rng(0)
    ps = [dm_test(rng.normal(size=300), rng.normal(size=300))["p"] for _ in range(400)]
    assert 0.02 < np.mean(np.array(ps) < 0.05) < 0.09          # rejects about 5% of the time when losses are exchangeable
    a = rng.normal(size=500) + 0.3
    b = rng.normal(size=500)
    r = dm_test(a, b)
    assert r["mean_diff"] > 0.2 and r["p"] < 0.001


def test_dm_hac_handles_autocorrelated_differentials():
    rng = np.random.default_rng(1)
    e = rng.normal(size=2000)
    d = np.convolve(e, np.ones(5) / 5, mode="same")           # strongly autocorrelated, mean zero
    naive = dm_test(d, np.zeros_like(d), h=1)["p"]
    hac = dm_test(d, np.zeros_like(d), h=6)["p"]
    assert hac >= naive - 1e-12                               # accounting for autocorrelation never makes the test more eager


def test_spa_does_not_reject_when_every_model_is_worse_or_equal():
    rng = np.random.default_rng(2)
    n = 600
    bench = rng.normal(size=n) + 1.0
    losses = {"bench": bench, **{f"m{k}": bench + rng.normal(size=n) * 0.2 + 0.05 for k in range(8)}}
    r = spa_test(losses, "bench", n_boot=400, seed=3)
    assert r["p_consistent"] > 0.2 and r["p_upper"] >= r["p_consistent"] - 1e-9


def test_spa_rejects_when_one_model_is_clearly_better_and_controls_the_search():
    rng = np.random.default_rng(4)
    n = 800
    bench = rng.normal(size=n) + 1.0
    noise = {f"m{k}": bench + rng.normal(size=n) * 0.3 + 0.02 for k in range(6)}
    good = {"good": bench - 0.25 + rng.normal(size=n) * 0.3}
    r = spa_test({"bench": bench, **noise, **good}, "bench", n_boot=400, seed=5)
    assert r["best_model"] == "good" and r["p_consistent"] < 0.01
    # a lucky-looking best of many pure-noise models must NOT look significant
    rng = np.random.default_rng(6)
    bench2 = rng.normal(size=n)
    junk = {f"j{k}": bench2 + rng.normal(size=n) * 0.5 for k in range(30)}
    r2 = spa_test({"bench": bench2, **junk}, "bench", n_boot=400, seed=7)
    assert r2["p_upper"] > 0.05


def test_stationary_bootstrap_block_lengths():
    rng = np.random.default_rng(8)
    idx = stationary_bootstrap_indices(1000, 50, 5.0, rng)
    steps = np.diff(idx, axis=1) % 1000
    assert 0.12 < np.mean(steps != 1) < 0.3                   # restarts about 1/5 of the time
    iid = stationary_bootstrap_indices(1000, 50, 1.0, rng)
    assert np.mean(np.diff(iid, axis=1) % 1000 != 1) > 0.95   # mean block 1 is the ordinary bootstrap


def test_benjamini_hochberg_matches_a_hand_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    r = benjamini_hochberg(p, q=0.05)
    assert r["adjusted"][0] == pytest.approx(0.01) and r["adjusted"][1] == pytest.approx(0.04)
    assert list(r["reject"][:2]) == [True, True] and not r["reject"][2:].any()
    assert np.all(np.diff(r["adjusted"]) >= -1e-12)           # adjusted p-values are monotone in the sorted p-values


def test_power_formulas_round_trip():
    mde = min_detectable_effect(n=272, sd=0.4)
    assert n_required(mde, 0.4) in (271, 272, 273)
    assert min_detectable_effect(4 * 272, 0.4) == pytest.approx(mde / 2)
