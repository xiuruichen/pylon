"""Invariants of the drive simulator, on a synthetic play-by-play table (no data directory needed)."""
import random

import numpy as np
import polars as pl
import pytest

from nflml.drive import RESULTS, PTS, calibrate_mult, drive_stats, fit, sim_drive

COLS = ["season", "season_type", "game_id", "posteam", "defteam", "fixed_drive", "fixed_drive_result", "play_type", "down", "ydstogo",
        "yardline_100", "yards_gained", "complete_pass", "interception", "fumble_lost", "sack", "touchdown", "field_goal_result",
        "kick_distance", "air_yards", "penalty", "two_point_attempt", "first_down", "penalty_team", "penalty_yards", "first_down_penalty"]


def synthetic_pbp(seasons=(2020, 2021, 2022), games=40, seed=0, boost_2022=False) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in seasons:
        for g in range(games):
            gid = f"{s}_{g}"
            for team in ("A", "B"):
                for drive in range(1, 11):
                    yl, down, ytg = int(rng.integers(40, 90)), 1, 10
                    result = None
                    for _ in range(12):
                        if down == 4:
                            if yl < 38:
                                made = rng.random() < 1 / (1 + np.exp(-(6.0 - 0.1 * (yl + 17))))
                                rows.append(dict(season=s, season_type="REG", game_id=gid, posteam=team, defteam="B" if team == "A" else "A", fixed_drive=drive,
                                                 play_type="field_goal", down=4, ydstogo=ytg, yardline_100=yl, yards_gained=0, field_goal_result="made" if made else "missed",
                                                 kick_distance=yl + 17, two_point_attempt=0))
                                result = "Field goal" if made else "Missed field goal"
                            else:
                                rows.append(dict(season=s, season_type="REG", game_id=gid, posteam=team, defteam="B" if team == "A" else "A", fixed_drive=drive,
                                                 play_type="punt", down=4, ydstogo=ytg, yardline_100=yl, yards_gained=0, two_point_attempt=0))
                                result = "Punt"
                            break
                        is_pass = rng.random() < 0.58
                        yds = int(rng.integers(-2, 12)) + (1000 if (boost_2022 and s == 2022 and not is_pass) else 0)
                        comp = is_pass and rng.random() < 0.65
                        sack = is_pass and rng.random() < 0.06
                        if sack:
                            yds, comp = -int(rng.integers(3, 9)), False
                        elif is_pass and not comp:
                            yds = 0
                        td = yds >= yl
                        rows.append(dict(season=s, season_type="REG", game_id=gid, posteam=team, defteam="B" if team == "A" else "A", fixed_drive=drive,
                                         play_type="pass" if is_pass else "run", down=down, ydstogo=ytg, yardline_100=yl, yards_gained=min(yds, yl),
                                         complete_pass=int(comp), interception=int(is_pass and not comp and not sack and rng.random() < 0.04), fumble_lost=0,
                                         sack=int(sack), touchdown=int(td), air_yards=int(rng.integers(0, 20)) if is_pass else None, penalty=0,
                                         two_point_attempt=0, first_down=int(yds >= ytg)))
                        if td:
                            result = "Touchdown"
                            break
                        yl, ytg = yl - yds, ytg - yds
                        if ytg <= 0:
                            down, ytg = 1, min(10, yl)
                        else:
                            down += 1
                    rows[-1]["fixed_drive_result"] = result or "Turnover on downs"
            # a few accepted penalties
            for k in range(6):
                rows.append(dict(season=s, season_type="REG", game_id=gid, posteam="A", defteam="B", fixed_drive=99, play_type="no_play", down=2, ydstogo=8,
                                 yardline_100=50, yards_gained=0, penalty=1, penalty_team="A" if k % 2 else "B", penalty_yards=5.0 if k % 2 else 10.0,
                                 first_down_penalty=0.0 if k % 2 else 1.0, two_point_attempt=0))
    df = pl.DataFrame(rows, infer_schema_length=None)
    return df.with_columns([pl.col(c).cast(pl.Float64) for c in ("down", "ydstogo", "yardline_100", "yards_gained") if c in df.columns]).select(
        [c for c in COLS if c in df.columns])


@pytest.fixture(scope="module")
def model():
    return fit(synthetic_pbp(), 2022)


def test_every_drive_ends_in_exactly_one_result(model):
    rng = random.Random(1)
    for _ in range(600):
        d = sim_drive(model, rng)
        assert d["result"] in RESULTS
        assert d["pts"] == PTS[d["result"]]
        assert d["plays"], "a drive has at least one play"
        last = d["plays"][-1]
        # only the last play can end the drive; earlier plays never score, kick or turn the ball over
        for p in d["plays"][:-1]:
            assert p["kind"] != "fg" and p["kind"] != "punt" and p["res"] not in ("td", "int", "fum")
        if d["result"] == "TD":
            assert last["res"] == "td" and last["yds"] >= last["yl"]
        if d["result"] == "FG":
            assert last["kind"] == "fg" and last["res"] == "made"


def test_outcome_shares_sum_to_one(model):
    s = drive_stats(model, 3000, seed=2)
    assert sum(s[r] for r in RESULTS) == pytest.approx(1.0)


def test_ball_never_crosses_the_goal_line_without_a_touchdown(model):
    rng = random.Random(3)
    for _ in range(600):
        for p in sim_drive(model, rng)["plays"]:
            assert 1 <= p["yl"] <= 99
            if p["res"] != "td" and p["kind"] in ("pass", "run", "sack"):
                assert p["yds"] < p["yl"]


def test_downs_reset_on_a_first_down_and_advance_otherwise(model):
    rng = random.Random(4)
    seen_conv = seen_adv = 0
    for _ in range(800):
        plays = sim_drive(model, rng)["plays"]
        for a, b in zip(plays, plays[1:]):
            if a["kind"] not in ("pass", "run", "sack") or b["kind"] == "pen" or a["res"] in ("td", "int", "fum"):
                continue
            if a.get("conv"):
                seen_conv += 1
                assert b["d"] == 1 and b["ytg"] == min(10, b["yl"])
            else:
                seen_adv += 1
                assert b["d"] == a["d"] + 1 and b["ytg"] == a["ytg"] - a["yds"]
    assert seen_conv > 50 and seen_adv > 50


def test_same_seed_same_drives_and_different_seed_differs(model):
    a = [sim_drive(model, random.Random(7)) for _ in range(1)]
    b = [sim_drive(model, random.Random(7)) for _ in range(1)]
    assert a == b
    ra, rb = random.Random(7), random.Random(8)
    assert [sim_drive(model, ra) for _ in range(30)] != [sim_drive(model, rb) for _ in range(30)]


def test_field_goal_probability_falls_with_distance(model):
    assert model.fg_b < 0
    assert model.fg_make(25) > model.fg_make(45) > model.fg_make(60)


def test_fit_uses_only_seasons_up_to_the_cutoff():
    df = synthetic_pbp(boost_2022=True)          # 2022 runs are huge (capped at the goal line, so 40+): any leak shows up in the run pools
    early = fit(df, 2021)
    late = fit(df, 2022)
    assert max(max(v) for v in early.run_pool.values()) < 20     # ordinary runs gain at most 11 yards in 2020-2021
    assert max(max(v) for v in late.run_pool.values()) > 40
    assert early.through == 2021 and late.through == 2022


def test_calibrated_pass_shift_hits_the_target_pass_rate(model):
    from nflml.drive import calibrate_shift

    for target in (0.45, 0.60):
        shift = calibrate_shift(model, target, 1.0, seed=3, n=4000)
        assert drive_stats(model, 6000, 21, shift, 1.0)["pass_rate"] == pytest.approx(target, abs=0.02)


def test_calibrated_multiplier_is_monotone_in_the_target(model):
    lo = calibrate_mult(model, 1.2, 0.0, seed=5, n=3000)
    hi = calibrate_mult(model, 3.0, 0.0, seed=5, n=3000)
    assert hi > lo
    assert drive_stats(model, 3000, 9, 0.0, hi)["pts"] > drive_stats(model, 3000, 9, 0.0, lo)["pts"]
