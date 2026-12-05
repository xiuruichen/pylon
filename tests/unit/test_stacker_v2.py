import numpy as np
import polars as pl

from nflml.models.stacker_v2 import StackerV2, apply_bands, residual_quantiles


def _frame(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.choice(["QB", "RB", "WR"], n)
    sim = rng.gamma(4, 3, n)
    ecr = rng.gamma(4, 3, n)
    sd = rng.uniform(3, 9, n)
    y = np.clip(0.45 * sim + 0.5 * ecr + 0.5 + rng.normal(0, sd * 0.5), 0, None)   # heteroscedastic noise tied to sim_sd
    return pl.DataFrame({"position": pos, "sim": sim, "ecr_wf": ecr, "ecr_rank": rng.uniform(1, 60, n), "l0": rng.gamma(4, 3, n),
                         "sim_sd": sd, "vegas_naive": rng.gamma(4, 3, n), "implied_pts": rng.uniform(17, 28, n),
                         "team_spread": rng.uniform(-7, 7, n), "played": np.ones(n, dtype=bool), "ppr_actual": y})


def test_linear_stack_recovers_signal_and_falls_back_without_consensus():
    d = _frame()
    tr, te = d.head(4500), d.tail(1500)
    m = StackerV2("A_lin_v1").fit(tr)
    p = m.predict(te)
    assert np.mean(np.abs(p - te["ppr_actual"].to_numpy())) < np.mean(np.abs(te["sim"].to_numpy() - te["ppr_actual"].to_numpy()))
    no_ecr = te.with_columns(pl.lit(None, dtype=pl.Float64).alias("ecr_wf"), pl.lit(None, dtype=pl.Float64).alias("ecr_rank"))
    q = m.predict(no_ecr)
    assert np.isfinite(q).all() and (q >= 0).all()          # fallback model, never NaN


def test_gbm_design_runs_and_is_nonnegative():
    d = _frame(3000)
    p = StackerV2("C_gbm").fit(d.head(2200)).predict(d.tail(800))
    assert p.shape == (800,) and np.isfinite(p).all() and (p >= 0).all()


def test_conformal_bands_cover_near_nominal_and_widen_with_spread():
    d = _frame(9000)
    tr, cal, te = d.head(3000), d.slice(3000, 3000), d.tail(3000)
    m = StackerV2("B_lin_sd").fit(tr)
    cal = cal.with_columns((pl.col("ppr_actual") - pl.Series(m.predict(cal))).alias("resid"))
    rq = residual_quantiles(cal)
    b = apply_bands(te, m.predict(te), rq)
    y = b["ppr_actual"].to_numpy()
    cov90 = float(((y >= b["lo90"].to_numpy()) & (y <= b["hi90"].to_numpy())).mean())
    cov50 = float(((y >= b["lo50"].to_numpy()) & (y <= b["hi50"].to_numpy())).mean())
    assert abs(cov90 - 0.90) < 0.04 and abs(cov50 - 0.50) < 0.05
    assert (b["lo90"] >= 0).all()
    hi_sd = b.filter(pl.col("sim_sd") > 7.5)
    lo_sd = b.filter(pl.col("sim_sd") < 4.5)
    assert (hi_sd["hi90"] - hi_sd["lo90"]).mean() > (lo_sd["hi90"] - lo_sd["lo90"]).mean()
