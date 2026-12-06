import numpy as np

from nflml.causal import qb_injury as q


def _mats(effect: float, n_treated=60, n_ctrl=120, seed=0):
    rng = np.random.default_rng(seed)
    n = n_treated + n_ctrl
    G = np.concatenate([np.full(n_treated, 8.0), np.full(n_ctrl, np.inf)])
    M = rng.normal(10, 1, (n, len(q.REL), 3))
    M[:n_treated, [q.REL.index(e) for e in (0, 1, 2, 3, 4)], :] += effect          # treated drop (or rise) from game g on
    return {8: M}, G


def test_recovers_a_known_effect_with_flat_pre_trends():
    mats, G = _mats(-2.0)
    est = q.att_event(mats, G)
    post = est[[q.REL.index(e) for e in range(0, 4)], 0]
    pre = est[[q.REL.index(e) for e in (-4, -3, -2)], 0]
    assert abs(post.mean() + 2.0) < 0.5
    assert abs(pre.mean()) < 0.5


def test_a_dip_in_the_base_period_is_exposed_by_the_pre_mean_base():
    mats, G = _mats(0.0)
    M = mats[8]
    M[:60, q.REL.index(-1), :] -= 3.0                                                  # treated teams dip in the game before treatment
    primary = q.att_event(mats, G)
    alt = q.att_event(mats, G, base="pre")
    assert primary[[q.REL.index(e) for e in (0, 1, 2, 3)], 0].mean() > 2.0            # base-period dip makes a spurious positive effect
    assert abs(alt[[q.REL.index(e) for e in (0, 1, 2, 3)], 0].mean()) < 0.5
    assert alt[q.REL.index(-1), 0] < -2.0


def test_bootstrap_weights_of_one_reproduce_the_point_estimate():
    mats, G = _mats(-1.0)
    assert np.allclose(q.att_event(mats, G), q.att_event(mats, G, np.ones(len(G))), equal_nan=True)
