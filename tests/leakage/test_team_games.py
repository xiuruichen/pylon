"""Perturbation tests: a game's features and predictions must not depend on its own result or on any later game."""
import polars as pl
import pytest

from nflml.backtest.team_games import game_table, schedule_rows
from nflml.data.pbp import load_pbp
from nflml.models.elo import EloParams, run_elo

OUTCOMES = ["home_score", "away_score", "margin", "total", "home_win"]


@pytest.fixture(scope="module")
def base():
    from nflml.config import settings
    from nflml.data.pbp import PBP_LONG_FILE

    if not (settings.raw_dir / "schedules.parquet").exists() or not PBP_LONG_FILE.exists():
        pytest.skip("needs ingested nflverse tables and `uv run nflml pbp --long` (CI has no data directory)")
    sched, pbp = schedule_rows(), load_pbp(long=True)
    g = game_table(pbp, sched)
    pick = g.filter((pl.col("season") == 2022) & (pl.col("week") == 10)).row(0, named=True)
    return sched, pbp, g, pick["game_id"], pick["gameday"]


def perturb(sched, pbp, gid, scores=21, epa=3.0):
    s = sched.with_columns(pl.when(pl.col("game_id") == gid).then(pl.col("home_score") + scores).otherwise(pl.col("home_score")).alias("home_score"))
    p = pbp.with_columns(pl.when(pl.col("game_id") == gid).then(pl.col("epa") + epa).otherwise(pl.col("epa")).alias("epa"))
    return s, p


def test_features_do_not_use_the_games_own_result(base):
    sched, pbp, g, gid, day = base
    s2, p2 = perturb(sched, pbp, gid)
    g2 = game_table(p2, s2)
    feats = [c for c in g.columns if c not in OUTCOMES]
    a, b = g.filter(pl.col("game_id") == gid).select(feats), g2.filter(pl.col("game_id") == gid).select(feats)
    assert a.equals(b), "features of a game changed when only that game's own result and plays changed"


def test_earlier_games_are_untouched_and_later_games_do_change(base):
    sched, pbp, g, gid, day = base
    s2, p2 = perturb(sched, pbp, gid)
    g2 = game_table(p2, s2)
    before = [c for c in g.columns if c not in OUTCOMES]
    assert g.filter(pl.col("gameday") < day).select(before).equals(g2.filter(pl.col("gameday") < day).select(before))
    later_a = g.filter(pl.col("gameday") > day).select("h_o_epa", "a_o_epa", "h_o_pts", "a_o_pts")
    later_b = g2.filter(pl.col("gameday") > day).select("h_o_epa", "a_o_epa", "h_o_pts", "a_o_pts")
    assert not later_a.equals(later_b), "the perturbation never reached later games (the test would be vacuous)"


def test_elo_pre_game_values_ignore_the_games_own_result(base):
    sched, pbp, g, gid, day = base
    s2, _ = perturb(sched, pbp, gid)
    e1, e2 = run_elo(sched, EloParams()), run_elo(s2, EloParams())
    assert e1.filter(pl.col("game_id") == gid).equals(e2.filter(pl.col("game_id") == gid))
    early = sched.filter(pl.col("gameday") < day)["game_id"]
    assert e1.filter(pl.col("game_id").is_in(early.implode())).equals(e2.filter(pl.col("game_id").is_in(early.implode())))
    assert not e1.equals(e2), "the perturbation never changed any later Elo value (the test would be vacuous)"


def test_model_prediction_ignores_the_games_own_result(base):
    from nflml.models.game_gbm import make_predictor

    sched, pbp, g, gid, day = base
    s2, p2 = perturb(sched, pbp, gid)
    g2 = game_table(p2, s2)
    elo = run_elo(sched, EloParams()).select("game_id", "elo_diff")
    elo2 = run_elo(s2, EloParams()).select("game_id", "elo_diff")
    season = g.filter(pl.col("game_id") == gid)["season"][0]
    need = ["spread_line", "total_line", "home_moneyline", "away_moneyline"]
    train = g.filter(pl.col("home_win").is_not_null() & (pl.col("season") < season)).drop_nulls(need)
    train2 = g2.filter(pl.col("home_win").is_not_null() & (pl.col("season") < season)).drop_nulls(need)
    one, one2 = g.filter(pl.col("game_id") == gid), g2.filter(pl.col("game_id") == gid)
    for kind in ("ridge", "gbm"):
        p1 = make_predictor(kind, False, elo)(train, one)
        p2_ = make_predictor(kind, False, elo2)(train2, one2)
        assert p1.equals(p2_), f"{kind}: the prediction of a game changed when only its own result changed"
