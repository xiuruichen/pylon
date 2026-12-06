import numpy as np
import polars as pl
import pytest

from nflml.models import play_nn as pn


def _toy(n=600, seed=0):
    rng = np.random.default_rng(seed)
    pbp = pl.DataFrame({
        "game_id": [f"g{i % 12}" for i in range(n)], "season": [2020] * n, "week": [1 + (i % 12) // 4 for i in range(n)], "season_type": ["REG"] * n,
        "posteam": ["A"] * n, "play_type": rng.choice(["pass", "run"], n).tolist(), "down": rng.integers(1, 4, n).tolist(), "two_point_attempt": [0] * n,
        "yards_gained": rng.integers(-5, 30, n).tolist(), "posteam_type": rng.choice(["home", "away"], n).tolist(), "ydstogo": rng.integers(1, 15, n).tolist(),
        "yardline_100": rng.integers(5, 95, n).tolist(), "fixed_drive": [i // 6 for i in range(n)], "fixed_drive_result": ["Punt"] * n, "sack": [0] * n, "interception": [0] * n, "complete_pass": rng.integers(0, 2, n).tolist()})
    frame = pl.DataFrame({"game_id": [f"g{i}" for i in range(12)], **{f"{h}_{c}": [float(i) for i in range(12)] for c in pn.COMPS for h in ("h", "a")}})
    return pbp, frame


def test_feature_allowlist_has_no_outcome_or_model_columns():
    for cols in pn.FEATURES.values():
        assert not (set(cols) & pn.FORBIDDEN)
    assert set(pn.FEATURES["ctx"]) < set(pn.FEATURES["full"])


def test_play_table_features_ignore_the_plays_own_outcome():
    pbp, frame = _toy()
    a = pn.play_table(pbp, frame)
    pbp2 = pbp.with_columns(pl.when(pl.col("game_id") == "g5").then(pl.col("yards_gained") + 40).otherwise(pl.col("yards_gained")).alias("yards_gained"))
    b = pn.play_table(pbp2, frame)
    cols = pn.FEATURES["full"]
    assert a.select(cols).equals(b.select(cols))
    assert not a.equals(b)


def test_floor_keeps_log_scores_finite_on_zero_mass_bins():
    a, _ = _toy()
    t = pn.play_table(a, _toy()[1])
    n = t.height
    h = pn.Heads(np.full(n, 0.5), np.tile([0.0, 0.0, 1.0, 0.0], (n, 1)), np.tile(np.eye(pn.NY)[0], (n, 1)), np.tile(np.eye(pn.NY)[0], (n, 1)))
    assert np.isfinite(pn.log_scores(h, t)["full"]).all()


def test_temperature_one_is_identity_and_perfect_rps_is_zero():
    p = np.array([[0.2, 0.3, 0.5]])
    assert np.allclose(pn.temper(p, 1.0), p)
    assert pn.temper(p, 2.0)[0, 2] < p[0, 2]
    pm = np.eye(5)[[2]]
    assert pn.rps(pm, np.array([2])) < 1e-2


def test_nn_is_deterministic_for_a_seed():
    pytest.importorskip("torch")
    pbp, frame = _toy()
    t = pn.play_table(pbp, frame)
    cfg = dict(width=16, dropout=0.0, wd=0.0, lr=1e-3, epochs=2)
    cols = pn.FEATURES["full"]
    h1 = pn.predict_nn(pn.fit_nn(t, cols, cfg, seed=3), t, cols)
    h2 = pn.predict_nn(pn.fit_nn(t, cols, cfg, seed=3), t, cols)
    assert np.array_equal(h1.call, h2.call) and np.array_equal(h1.comp, h2.comp)
