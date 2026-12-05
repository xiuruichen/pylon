"""Joint-structure validation: role-pair residual correlations, shuffle ablation, copula comparison."""
import json
from datetime import datetime

import numpy as np
import polars as pl
from scipy.stats import norm

from nflml.backtest.dataset import build_dataset
from nflml.backtest.sim_ladder import simulate_season
from nflml.config import settings
from nflml.eval.multivariate import energy_score, variogram_score
from nflml.tracking.provenance import stamp

ROLES = ["QB1", "RB1", "WR1", "WR2"]
PAIRS = [("QB1", "WR1"), ("QB1", "WR2"), ("QB1", "RB1"), ("WR1", "WR2"), ("RB1", "WR1")]
MIN_SIMS = 100


def _roles(meta: pl.DataFrame) -> dict[tuple, dict[str, int]]:
    """(season, week, team) -> role -> column index in the aligned sim matrix. Core players only (p_active >= .8)."""
    m = meta.with_row_index("_c").filter(pl.col("p_active") >= 0.8)
    out = {}
    for key, g in m.group_by(["season", "week", "team"]):
        d = {}
        qb = g.filter(pl.col("position") == "QB").sort("att_share_prior", descending=True, nulls_last=True)
        rb = g.filter(pl.col("position") == "RB").sort("carry_share_prior", descending=True, nulls_last=True)
        wr = g.filter(pl.col("position") == "WR").sort("tgt_share_prior", descending=True, nulls_last=True)
        if qb.height: d["QB1"] = qb["_c"][0]
        if rb.height: d["RB1"] = rb["_c"][0]
        if wr.height > 0: d["WR1"] = wr["_c"][0]
        if wr.height > 1: d["WR2"] = wr["_c"][1]
        out[key] = d
    return out


def _games(meta: pl.DataFrame, actual: dict, roles: dict, raw: np.ndarray, active: np.ndarray, need: list[str]):
    """Yield (key, aligned sims (n, d) masked to all-active, realized (d,)) for complete team-games."""
    pid = meta["player_id"].to_list()
    for key, d in roles.items():
        if not all(r in d for r in need):
            continue
        cols = [d[r] for r in need]
        y = [actual.get((key[0], key[1], key[2], pid[c])) for c in cols]
        if any(v is None for v in y):
            continue
        mask = active[:, cols].all(1)
        if mask.sum() < MIN_SIMS:
            continue
        yield key, raw[mask][:, cols].astype(float), np.array(y, dtype=float)


def _actual(df: pl.DataFrame) -> dict:
    return {(r["season"], r["week"], r["team"], r["player_id"]): r["ppr_points"] for r in df.iter_rows(named=True)}


def role_pair_corr(meta, raw, active, actual, seasons, n_boot=1000, seed=0) -> dict:
    roles = _roles(meta)
    res = {}
    for a, b in PAIRS:
        sx = sy = sxx = syy = sxy = 0.0
        resid = []
        for key, X, y in _games(meta, actual, roles, raw, active, [a, b]):
            Xc = X - X.mean(0)
            sxx += (Xc[:, 0] ** 2).sum(); syy += (Xc[:, 1] ** 2).sum(); sxy += (Xc[:, 0] * Xc[:, 1]).sum()
            resid.append((key[0], key[1], *(y - X.mean(0))))
        r = np.array(resid)
        sim_corr = sxy / np.sqrt(sxx * syy)
        real = np.corrcoef(r[:, 2], r[:, 3])[0, 1]
        rng = np.random.default_rng(seed)
        wk = {w: np.where((r[:, 0] == w[0]) & (r[:, 1] == w[1]))[0] for w in {(x[0], x[1]) for x in r}}
        keys = list(wk)
        boots = []
        for _ in range(n_boot):
            idx = np.concatenate([wk[keys[i]] for i in rng.integers(0, len(keys), len(keys))])
            boots.append(np.corrcoef(r[idx, 2], r[idx, 3])[0, 1])
        res[f"{a}-{b}"] = {"simulated": float(sim_corr), "realized": float(real),
                           "realized_ci95": [float(np.quantile(boots, .025)), float(np.quantile(boots, .975))], "n_games": len(r)}
    return res


def fit_copula_R(meta, raw, active, actual) -> np.ndarray:
    """Role-pair Gaussian-copula correlation from REALIZED training-season residuals (what an analyst would fit)."""
    roles = _roles(meta)
    rows = [y - X.mean(0) for _, X, y in _games(meta, actual, roles, raw, active, ROLES)]
    R = np.corrcoef(np.array(rows).T)
    w, v = np.linalg.eigh(R)
    R = (v * np.clip(w, 1e-3, None)) @ v.T
    d = np.sqrt(np.diag(R))
    return R / d[:, None] / d[None, :]


def joint_scores(meta, raw, active, actual, R, seed=0) -> dict:
    roles, rng = _roles(meta), np.random.default_rng(seed)
    L = np.linalg.cholesky(R)
    rec = {"sim": [], "independent": [], "copula": []}
    wk = []
    for key, X, y in _games(meta, actual, roles, raw, active, ROLES):
        n = len(X)
        ind = np.column_stack([X[rng.permutation(n), j] for j in range(X.shape[1])])   # shuffle ablation
        z = rng.standard_normal((n, X.shape[1])) @ L.T                                  # same marginals, fitted dependence
        srt = np.sort(X, axis=0)
        cop = np.column_stack([srt[np.minimum((norm.cdf(z[:, j]) * n).astype(int), n - 1), j] for j in range(X.shape[1])])
        for name, S in (("sim", X), ("independent", ind), ("copula", cop)):
            rec[name].append((energy_score(S, y, rng), variogram_score(S, y)))
        wk.append((key[0], key[1]))
    out = {"n_team_games": len(wk)}
    arr = {k: np.array(v) for k, v in rec.items()}
    for k, v in arr.items():
        out[k] = {"energy": float(v[:, 0].mean()), "variogram": float(v[:, 1].mean())}
    def boot(a, b, col, n_boot=1000):
        d = arr[a][:, col] - arr[b][:, col]
        w = np.array([hash(x) for x in wk])
        uniq = np.unique(w)
        groups = [np.where(w == u)[0] for u in uniq]
        bs = [d[np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])].mean() for _ in range(n_boot)]
        return [float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    out["diff_ci95"] = {f"{a}_minus_{b}_{m}": boot(a, b, c) for a, b in (("sim", "independent"), ("sim", "copula")) for m, c in (("energy", 0), ("variogram", 1))}
    return out


def run_joint(n_sims: int = 1000) -> dict:
    ppr = build_dataset().select("season", "week", "team", "player_id", "ppr_points")
    # copula dependence is fitted on 2019-2020 realized residuals (simulator fit through 2018)
    mt, _ = simulate_season([2019, 2020], 500, train_end=2018)
    R = fit_copula_R(mt, mt.raw, mt.active, _actual(ppr.filter(pl.col("season").is_in([2019, 2020]))))
    mv, _ = simulate_season([2021], n_sims)
    act = _actual(ppr.filter(pl.col("season") == 2021))
    out = {**stamp(), "seasons": [2021], "n_sims": n_sims, "copula_R_roles": ROLES, "copula_R": R.round(3).tolist(),
           "role_pair_residual_corr": role_pair_corr(mv, mv.raw, mv.active, act, [2021]),
           "joint_scores": joint_scores(mv, mv.raw, mv.active, act, R)}
    d = settings.data_dir / "runs"
    (d / f"joint_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float))
    return out
