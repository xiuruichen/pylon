import numpy as np
import polars as pl
from hypothesis import given, settings, strategies as st

from nflml.models.sim.player_engine import EngineParams, multinomial_rows, simulate_team
from nflml.models.sim.stage1_script import Stage1Params, simulate_games


def _params(rho=-0.1):
    return Stage1Params(
        alpha=1.0, r_pts=6.0, rho=rho, plays_coef=np.array([30.0, 0.2, 0.1, -0.1]), r_plays=60.0,
        share_coef=np.array([-0.5, 0.8, 0.5, -0.4, 0.0]), tau_share=0.1,
        td_table={p: np.array([max(p // 7, 0)]) for p in range(0, 80)},
    )


def _game(h=24.5, a=20.5):
    return pl.DataFrame({
        "h_implied_pts": [h], "a_implied_pts": [a],
        "h_plays_prior": [64.0], "a_plays_prior": [64.0], "h_share_prior": [0.58], "a_share_prior": [0.58],
        "h_def_share_prior": [0.58], "a_def_share_prior": [0.58],
    })


def test_vegas_anchor_margin_and_total():
    out = simulate_games(_params(), _game(), 40_000, np.random.default_rng(3))
    margin = out["h"]["pts"][:, 0] - out["a"]["pts"][:, 0]
    total = out["h"]["pts"][:, 0] + out["a"]["pts"][:, 0]
    assert abs(margin.mean() - 4.0) < 0.3          # spread_line > 0 => home favored by 4
    assert abs(np.median(margin) - 4.0) <= 1.0
    assert abs(total.mean() - 45.0) < 0.3


def test_game_script_shifts_pass_share():
    out = simulate_games(_params(), _game(), 40_000, np.random.default_rng(4))
    share = out["h"]["dropbacks"][:, 0] / out["h"]["plays"][:, 0]
    margin = out["h"]["pts"][:, 0] - out["a"]["pts"][:, 0]
    assert np.corrcoef(margin, share)[0, 1] < -0.2  # trailing teams throw more, emergently


@settings(max_examples=30, deadline=None)
@given(st.integers(0, 80), st.integers(2, 6), st.integers(0, 2**31 - 1))
def test_multinomial_conserves_total(n, k, seed):
    rng = np.random.default_rng(seed)
    P = rng.dirichlet(np.ones(k), size=50)
    out = multinomial_rows(np.full(50, n), P, rng)
    assert (out.sum(1) == n).all() and (out >= 0).all()


def test_simulate_team_shapes_and_sanity():
    eng = EngineParams(45.0, 7.0, {"WR": 0.61, "RB": 0.75}, {"WR": 13.0, "RB": 8.0}, {"QB": 4.2, "WR": 6.0, "RB": 4.2},
                       0.66, 10.9, 1.2, 0.5, 0.063, 0.024, 0.004, 0.006, 0.66, 0.97,
                       {"WR": 0.03, "RB": 0.03, "QB": 0.0}, {"RB": 0.05, "WR": 0.005, "QB": 0.02})
    rows = pl.DataFrame({
        "position": ["QB", "RB", "WR", "WR"], "tgt_share_prior": [None, 0.1, 0.25, 0.2],
        "carry_share_prior": [0.08, 0.6, 0.0, None], "att_share_prior": [1.0, None, None, None],
        "p_active": [1.0, 1.0, 0.9, 0.5],
        "rec_pg_prior": [None, 2.0, 5.0, 4.0], "tgt_pg_prior": [None, 3.0, 8.0, 6.0],
        "recyd_pg_prior": [None, 15.0, 70.0, 55.0], "car_pg_prior": [3.0, 15.0, 0.2, None],
        "rushyd_pg_prior": [15.0, 65.0, 1.0, None],
    })
    S = 4000
    rng = np.random.default_rng(0)
    ppr, active = simulate_team(eng, rows, {"other_tgt_share_prior": 0.2, "other_car_share_prior": 0.04},
                        np.full(S, 38), np.full(S, 26), np.full(S, 3), rng)
    assert ppr.shape == (S, 4) and np.isfinite(ppr).all()
    assert 12 < ppr[active[:, 0], 0].mean() < 30      # QB
    assert abs(active[:, 3].mean() - 0.5) < 0.05 and (ppr[~active[:, 3], 3] == 0).all()
    assert ppr.min() > -10


def test_teammate_joint_structure_is_positive():
    """QB and WR outcomes must be positively correlated in the ALIGNED sims (QB yards derive from receivers)."""
    eng = EngineParams(45.0, 7.0, {"WR": 0.61, "RB": 0.75}, {"WR": 13.0, "RB": 8.0}, {"QB": 4.2, "WR": 6.0, "RB": 4.2},
                       0.66, 10.9, 1.2, 0.5, 0.063, 0.024, 0.004, 0.006, 0.66, 0.97,
                       {"WR": 0.03, "RB": 0.03, "QB": 0.0}, {"RB": 0.05, "WR": 0.005, "QB": 0.02})
    rows = pl.DataFrame({
        "position": ["QB", "WR", "WR"], "tgt_share_prior": [None, 0.3, 0.2], "carry_share_prior": [0.08, 0.0, 0.0],
        "att_share_prior": [1.0, None, None], "p_active": [1.0, 1.0, 1.0],
        "rec_pg_prior": [None, 5.0, 4.0], "tgt_pg_prior": [None, 8.0, 6.0], "recyd_pg_prior": [None, 70.0, 55.0],
        "car_pg_prior": [3.0, 0.2, None], "rushyd_pg_prior": [15.0, 1.0, None],
    })
    S = 6000
    ppr, active = simulate_team(eng, rows, {"other_tgt_share_prior": 0.2, "other_car_share_prior": 0.04},
                                np.full(S, 38), np.full(S, 26), np.full(S, 3), np.random.default_rng(1))
    assert np.corrcoef(ppr[:, 0], ppr[:, 1])[0, 1] > 0.15
