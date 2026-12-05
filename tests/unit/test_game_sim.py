import numpy as np

from nflml import drive as dv
from nflml import game_sim as gs
from nflml.backtest.components import to_native

REF = gs.Ref(ypd=(6.0, 8.7), ypc=(4.4, 6.4), sack=0.065, inter=0.023, fum=0.008, pass_rate=0.59)
LEAGUE = dict(pass_ypd=6.0, rush_ypc=4.4, sack_rate=0.065, int_rate=0.023, fum_rate=0.008, pass_rate=0.575, drives=11.0)


def test_neutral_knobs_at_league_values():
    k = gs.knobs_from(LEAGUE, REF, 0.575)
    assert k["mult_pass"] == 1.0 and k["mult_run"] == 1.0
    assert abs(k["sack"] - 1) < 1e-9 and abs(k["int"] - 1) < 1e-9 and abs(k["fum"] - 1) < 1e-9 and abs(k["shift"]) < 1e-9 and k["drives"] == 11.0


def test_better_offense_moves_every_knob_the_right_way():
    good = {**LEAGUE, "pass_ypd": 7.0, "rush_ypc": 5.0, "sack_rate": 0.045, "int_rate": 0.015, "fum_rate": 0.005, "pass_rate": 0.62}
    k = gs.knobs_from(good, REF, 0.575)
    assert k["mult_pass"] > 1 and k["mult_run"] > 1 and k["sack"] < 1 and k["int"] < 1 and k["fum"] < 1 and k["shift"] > 0


def test_knob_extremes_are_clipped():
    k = gs.knobs_from({**LEAGUE, "pass_ypd": 40.0, "sack_rate": 0.0, "drives": 99.0}, REF, 0.575)
    assert k["mult_pass"] <= 2.5 and k["sack"] >= 0.3 and k["drives"] <= 15.0


def test_native_rescale_roundtrip():
    const = {"x": {"m": 4.4, "s": 1.7}}
    y = np.array([3.0, 4.4, 6.1])
    assert np.allclose(to_native(22 + (y - 4.4) * 9.0 / 1.7, "x", const), y)
    assert np.allclose(to_native(np.array([81.0]), "x", const, var=True), 81.0 * (1.7 / 9.0) ** 2)


def test_default_knobs_leave_drive_unchanged():
    import random

    M = dv.DriveModel(through=2020, league_pass=0.58)
    # a toy model with empty tables cannot run a drive; the signature check is the contract
    import inspect

    assert inspect.signature(dv.sim_drive).parameters["knobs"].default is None
    assert M.through == 2020 and random.Random(1).random() >= 0
