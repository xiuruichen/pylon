"""Walk-forward comparison of play-outcome models (empirical tables, LightGBM, neural ensemble) on the drive simulator's factorization.

Protocol (fixed in docs/PLAN_V2.md before any 2024 score): for test season s the learned models train on seasons up to s-2 and fit temperature on s-1; the
empirical incumbent uses the drive model fitted through s-1. Hyperparameters are tuned on one fold only (test 2020) with six configurations per family.
Dev = 2021 to 2023, validation = 2024 (scored once), 2025 untouched.
"""
import json

import numpy as np
import polars as pl

from nflml import drive as dv
from nflml.config import settings
from nflml.eval.stat_tests import dm_test
from nflml.models import play_nn as pn

LGBM_GRID = [dict(leaves=7, lr=0.08, n=150), dict(leaves=15, lr=0.08, n=150), dict(leaves=31, lr=0.05, n=200), dict(leaves=15, lr=0.03, n=300),
             dict(leaves=63, lr=0.05, n=150), dict(leaves=7, lr=0.15, n=100)]
NN_GRID = [dict(width=64, dropout=0.0, wd=1e-4, lr=2e-3, epochs=10), dict(width=128, dropout=0.0, wd=1e-4, lr=2e-3, epochs=10),
           dict(width=128, dropout=0.1, wd=1e-3, lr=2e-3, epochs=12), dict(width=256, dropout=0.1, wd=1e-3, lr=1e-3, epochs=12),
           dict(width=256, dropout=0.2, wd=1e-2, lr=1e-3, epochs=15), dict(width=128, dropout=0.2, wd=1e-3, lr=3e-3, epochs=12)]
OUT = settings.data_dir / "runs" / "play_nn"


def season_tables(pbp: pl.DataFrame, s: int):
    from nflml.game_sim import component_frame

    t = pn.play_table(pbp, component_frame(s, upto=True))
    return t.filter(pl.col("season") <= s - 2), t.filter(pl.col("season") == s - 1), t.filter(pl.col("season") == s)


def fit_predict(pbp, s: int, lgbm_cfg: dict, nn_cfg: dict, members: int = 5, models: tuple = ("empirical", "lgbm_ctx", "lgbm_full", "nn_ctx", "nn_full")) -> tuple:
    train, cal, test = season_tables(pbp, s)
    out = {}
    if "empirical" in models:
        out["empirical"] = pn.empirical_heads(dv.fit(pbp, s - 1), test)
    for fs in ("ctx", "full"):
        cols = pn.FEATURES[fs]
        if f"lgbm_{fs}" in models:
            m = pn.fit_lgbm(train, cols, lgbm_cfg)
            T = pn.calibrate(pn.predict_lgbm(m, cal, cols), cal)
            out[f"lgbm_{fs}"] = pn.apply_temperature(pn.predict_lgbm(m, test, cols), T)
        if f"nn_{fs}" in models:
            mem = [pn.fit_nn(train, cols, nn_cfg, seed=k) for k in range(members)]
            T = pn.calibrate(pn.average([pn.predict_nn(x, cal, cols) for x in mem]), cal)
            out[f"nn_{fs}"] = pn.apply_temperature(pn.average([pn.predict_nn(x, test, cols) for x in mem]), T)
    return test, out


def summarize_fold(test: pl.DataFrame, out: dict) -> dict:
    res = {}
    isp, oc = test["is_pass"].to_numpy().astype(bool), test["outcome"].to_numpy()
    comp_m = isp & (oc == 2)
    yb = pn.ybin(test["yards"].to_numpy())
    for name, h in out.items():
        ls = pn.log_scores(h, test)
        res[name] = {k: float(np.nanmean(v)) for k, v in ls.items()} | {
            "rps_comp": pn.rps(h.comp[comp_m], yb[comp_m]), "rps_run": pn.rps(h.run[~isp], yb[~isp]), "ece_call": pn.ece(h.call, test["is_pass"].to_numpy().astype(float))}
    return res


def tune(pbp, seed_members: int = 2) -> dict:
    """One fold (test 2020), six configurations per family, selected by full-play log score."""
    out = {"lgbm": [], "nn": []}
    default_l, default_n = LGBM_GRID[1], NN_GRID[1]
    for cfg in LGBM_GRID:
        test, o = fit_predict(pbp, 2020, cfg, default_n, models=("lgbm_full",))
        out["lgbm"].append({"cfg": cfg, "full": summarize_fold(test, o)["lgbm_full"]["full"]})
    for cfg in NN_GRID:
        test, o = fit_predict(pbp, 2020, default_l, cfg, members=seed_members, models=("nn_full",))
        out["nn"].append({"cfg": cfg, "full": summarize_fold(test, o)["nn_full"]["full"]})
    out["best"] = {f: max(out[f], key=lambda r: r["full"])["cfg"] for f in ("lgbm", "nn")}
    return out


def evaluate(pbp, seasons: list[int], lgbm_cfg: dict, nn_cfg: dict, members: int = 5) -> dict:
    per, rows = {}, []
    for s in seasons:
        test, out = fit_predict(pbp, s, lgbm_cfg, nn_cfg, members)
        per[s] = summarize_fold(test, out)
        df = test.select("game_id", "season", "week")
        for name, h in out.items():
            df = df.with_columns(pl.Series(name, pn.log_scores(h, test)["full"]))
        rows.append(df)
    plays = pl.concat(rows)
    return {"per_season": per, "plays": plays}


def paired(plays: pl.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean full-play log score of a minus b with a game-clustered bootstrap CI and a Diebold-Mariano test on week sums."""
    g = plays.group_by("game_id").agg((pl.col(a) - pl.col(b)).sum().alias("s"), pl.len().alias("n"))
    s, n = g["s"].to_numpy(), g["n"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(s), (n_boot, len(s)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    wk = plays.group_by("season", "week").agg((pl.col(a) - pl.col(b)).mean().alias("d")).sort("season", "week")
    return {"mean_diff": float(s.sum() / n.sum()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "dm_p": dm_test(wk["d"].to_numpy(), np.zeros(wk.height))["p"]}


def run(seasons: list[int], lgbm_cfg: dict, nn_cfg: dict, tag: str) -> dict:
    from nflml.data.pbp import load_pbp

    r = evaluate(load_pbp(), seasons, lgbm_cfg, nn_cfg)
    plays = r.pop("plays")
    names = [c for c in plays.columns if c not in ("game_id", "season", "week")]
    r["mean_full_log_score"] = {n: float(plays[n].mean()) for n in names}
    r["paired"] = {f"{a}_minus_{b}": paired(plays, a, b) for a in names for b in names if a != b and (b == "empirical" or {a, b} == {"nn_full", "lgbm_full"} or {a, b} == {"nn_full", "nn_ctx"})}
    r["config"] = {"lgbm": lgbm_cfg, "nn": nn_cfg, "seasons": seasons}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"eval_{tag}.json").write_text(json.dumps(r, indent=2, default=float), encoding="utf-8")
    plays.write_parquet(OUT / f"plays_{tag}.parquet")
    return r
