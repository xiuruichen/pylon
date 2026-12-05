"""Dynamic rating filter on synthetic leagues with known truth (needs the optional `ml` extra; skipped without it)."""
import numpy as np
import polars as pl
import pytest

pytest.importorskip("jax")
pytest.importorskip("numpyro")

from nflml.models import bayes_ratings as br  # noqa: E402

NOISE = 4.0            # small relative to the rating spread (3), so a short synthetic league carries enough signal to test recovery
HP = dict(sigma=NOISE, q_o=0.3, q_d=0.3, tau_o=1.0, tau_d=1.0, rho=0.7, q_mu=0.1, h=2.0)
N_TEAMS = 8


def league(seed=0, seasons=3, weeks=14):
    """Teams with random-walk offense/defense; each week the teams are paired at random."""
    rng = np.random.default_rng(seed)
    o, d = rng.normal(0, 3, N_TEAMS), rng.normal(0, 3, N_TEAMS)
    rows = []
    for s in range(2020, 2020 + seasons):
        o, d = 0.7 * o + rng.normal(0, 1, N_TEAMS), 0.7 * d + rng.normal(0, 1, N_TEAMS)
        for w in range(1, weeks + 1):
            o, d = o + rng.normal(0, 0.3, N_TEAMS), d + rng.normal(0, 0.3, N_TEAMS)
            perm = rng.permutation(N_TEAMS)
            for k in range(N_TEAMS // 2):
                h, a = int(perm[2 * k]), int(perm[2 * k + 1])
                yh = 22 + 2.0 + o[h] + d[a] + rng.normal(0, NOISE)
                ya = 22 + o[a] + d[h] + rng.normal(0, NOISE)
                rows.append((s, w, f"{s}_{w}_{k}", f"T{h}", f"T{a}", float(yh), float(ya), o[h] + d[a]))
    return pl.DataFrame(rows, schema=["season", "week", "game_id", "home_team", "away_team", "y_home", "y_away", "true_home_edge"], orient="row")


def panel_of(g):
    return br.build_panel(g.drop("true_home_edge"))


def test_filter_beats_a_league_average_on_synthetic_truth():
    g = league()
    out = br.predict(panel_of(g), {k: np.array([v]) for k, v in HP.items()}, n_draws=1)["games"].join(g, on="game_id")
    late = out.filter(pl.col("season") >= 2021)
    edge_hat = (late["mu_home"] - 24.0)                     # mu (22) + home edge (2) removed: what the filter thinks o_home + d_away is
    err_filter = ((edge_hat - late["true_home_edge"]) ** 2).mean()
    err_flat = (late["true_home_edge"] ** 2).mean()          # predicting "no team differences"
    assert err_filter < err_flat, (err_filter, err_flat)
    assert np.corrcoef(edge_hat.to_numpy(), late["true_home_edge"].to_numpy())[0, 1] > 0.4


def test_recentre_keeps_predictions_and_zero_mean_ratings():
    import jax.numpy as jnp

    N = 5
    rng = np.random.default_rng(1)
    x = jnp.asarray(rng.normal(size=1 + 2 * N))
    A = rng.normal(size=(1 + 2 * N, 1 + 2 * N))
    P = jnp.asarray(A @ A.T)
    x2, P2 = br._recentre(x, P, N)
    assert abs(float(x2[1:1 + N].sum())) < 1e-9 and abs(float(x2[1 + N:].sum())) < 1e-9
    for i, j in [(0, 1), (2, 4)]:                       # predicted mean and variance of mu + o_i + d_j are unchanged
        h = np.zeros(1 + 2 * N)
        h[0], h[1 + i], h[1 + N + j] = 1, 1, 1
        assert abs(h @ np.asarray(x) - h @ np.asarray(x2)) < 1e-9
        assert abs(h @ np.asarray(P) @ h - h @ np.asarray(P2) @ h) < 1e-7


def test_prediction_for_a_game_ignores_its_own_result_and_everything_later():
    g = league(seed=3)
    base = br.predict(panel_of(g), {k: np.array([v]) for k, v in HP.items()}, n_draws=1)["games"]
    target = g.filter((pl.col("season") == 2021) & (pl.col("week") == 5)).row(0, named=True)
    g2 = g.with_columns(pl.when(pl.col("game_id") == target["game_id"]).then(pl.col("y_home") + 40).otherwise(pl.col("y_home")).alias("y_home"))
    pert = br.predict(panel_of(g2), {k: np.array([v]) for k, v in HP.items()}, n_draws=1)["games"]
    key = lambda df: df.sort("game_id")
    same_or_earlier = (pl.col("season") < 2021) | ((pl.col("season") == 2021) & (pl.col("week") <= 5))
    a, b = key(base.filter(same_or_earlier)), key(pert.filter(same_or_earlier))
    assert np.array_equal(a["mu_margin"].to_numpy(), b["mu_margin"].to_numpy()), "a game's prior changed when only its own or a later result changed"
    later_a, later_b = key(base.filter(~same_or_earlier)), key(pert.filter(~same_or_earlier))
    assert not np.allclose(later_a["mu_margin"].to_numpy(), later_b["mu_margin"].to_numpy()), "perturbation never reached later games (vacuous test)"


def test_unplayed_games_are_predicted_but_not_used():
    g = league(seed=5, seasons=2)
    last = g["season"].max()
    played = g.with_columns(pl.when((pl.col("season") == last) & (pl.col("week") > 10)).then(None).otherwise(pl.col("y_home")).alias("y_home"),
                            pl.when((pl.col("season") == last) & (pl.col("week") > 10)).then(None).otherwise(pl.col("y_away")).alias("y_away"))
    out = br.predict(panel_of(played), {k: np.array([v]) for k, v in HP.items()}, n_draws=1)["games"]
    assert out.height == g.height and out["mu_margin"].is_finite().all() and (out["var_margin"] > 0).all()


def test_laplace_fit_recovers_the_noise_scale_and_home_edge():
    g = league(seed=7, seasons=4)
    d = br.fit_laplace(panel_of(g), n_draws=100, seed=1)
    assert d["_diag"]["converged"]
    assert 3.0 < float(np.median(d["sigma"])) < 5.0
    assert 0.5 < float(np.median(d["h"])) < 3.5
