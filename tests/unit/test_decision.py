import copy
import random

import numpy as np
import pytest

from nflml import decision as dc
from nflml import drive as dv

pbp_mod = pytest.importorskip("nflml.data.pbp")


@pytest.fixture(scope="module")
def setup():
    try:
        pbp = pbp_mod.load_pbp()
    except Exception:
        pytest.skip("no play-by-play data")
    M = dv.fit(pbp, 2023)
    pools = dc.punt_pools(pbp, 2023)
    return M, pools, dc.solve(M, pools, iters=40)


def test_field_goal_range_is_monotone(setup):
    """With a short distance to go, the field goal is never preferred farther from the goal than the last yard at which it is, beyond the make-probability cliff."""
    sol = setup[2]
    best = [dc.recommend(sol, 8, yl)["action"] for yl in range(1, 100)]
    # field goal is chosen in a contiguous band; nothing chooses it beyond 62 yards to goal
    idx = [i + 1 for i, a in enumerate(best) if a == "field_goal"]
    assert idx and max(idx) <= 62
    assert idx == list(range(min(idx), max(idx) + 1))


def test_value_orderings(setup):
    sol = setup[2]
    V = sol["V"]
    assert V[1, 10, 25] > V[1, 10, 75] > V[1, 10, 99]            # closer to the goal is worth more
    assert dc.recommend(sol, 20, 70)["action"] == "punt"
    assert dc.recommend(sol, 1, 2)["values"]["go"] > dc.recommend(sol, 10, 2)["values"]["go"]


def test_dp_matches_simulation_with_forced_go(setup):
    """Always-go on fourth down, no penalties: the DP value of a state equals the simulated mean terminal value within Monte Carlo error."""
    M, pools, _ = setup
    M2 = copy.deepcopy(M)
    M2.p_pd = M2.p_po = 0.0
    M2.fourth = {k: (1.0, 0.0, 0.0) for k in M2.fourth}
    sol = dc.solve(M2, pools, iters=40, fourth="go")
    V = sol["V"]
    E = lambda x: V[1, min(10, int(min(max(x, 1), 99))), int(min(max(x, 1), 99))]
    rng = random.Random(7)
    for down, ytg, yl in [(1, 10, 60), (2, 6, 35), (4, 3, 45)]:
        vals = []
        for _ in range(6000):
            d = dv.sim_drive(M2, rng, start=yl, down0=down, ytg0=ytg)
            if d["result"] == "TD":
                vals.append(7.0 - E(75))
            else:
                last = d["plays"][-1]
                vals.append(-E(100 - (last["yl"] - last["yds"])))
        se = np.std(vals) / np.sqrt(len(vals))
        assert abs(np.mean(vals) - V[down, ytg, yl]) < 4 * se + 0.05
