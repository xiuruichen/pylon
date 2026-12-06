import copy
import random

import numpy as np
import pytest

from nflml import drive as dv
from nflml.models import play_nn as pn
from nflml.models import play_tables as pt

pbp_mod = pytest.importorskip("nflml.data.pbp")


@pytest.fixture(scope="module")
def M():
    try:
        return dv.fit(pbp_mod.load_pbp(), 2023)
    except Exception:
        pytest.skip("no play-by-play data")


def test_default_leaves_the_empirical_simulator_unchanged(M):
    assert M.tables is None
    r = dv.drive_stats(M, 10000, 1)
    assert abs(r["pts"] - 1.983) < 5e-4          # value recorded before the learned-table path existed


def test_tables_path_runs_and_stays_in_bounds(M):
    shape = (5, pt.YT + 1, 100)
    uni = np.cumsum(np.full(shape + (pn.NY,), 1.0 / pn.NY), -1)
    M2 = copy.copy(M)
    M2.tables = pt.PlayTables(np.full(shape, 0.55), np.tile(np.array([0.06, 0.02, 0.6, 0.32]), shape + (1,)), uni, uni)
    rng = random.Random(3)
    ds = [dv.sim_drive(M2, rng) for _ in range(300)]
    assert all(d["result"] in dv.RESULTS for d in ds)
    assert max(p["yds"] for d in ds for p in d["plays"]) <= 99
