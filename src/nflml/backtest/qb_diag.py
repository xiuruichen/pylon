"""T4 diagnostic: where does the simulator's QB bias come from? Simulated component means vs realized components.

Season 2021 (simulator fit through 2020), QBs who played and threw at least 10 passes. Exploratory.
"""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.dataset import _norm, _raw
from nflml.backtest.sim_ladder import simulate_season
from nflml.config import settings
from nflml.tracking.provenance import stamp

PTS = {"pass_yd": 0.04, "pass_td": 4.0, "ints": -2.0, "rush_yd": 0.1, "rush_td": 6.0, "fum": -2.0}


def run_qb_diag(season: int = 2021, n_sims: int = 400, seed: int = 5, **sim_kwargs) -> dict:
    coll: list = []
    simulate_season([season], n_sims, seed=seed, train_end=season - 1, allow_test=True, collect=coll, **sim_kwargs)
    real = (_raw("player_stats").filter((pl.col("season") == season) & (pl.col("season_type") == "REG") & (pl.col("position") == "QB"))
            .with_columns(_norm("team"), (pl.col("sack_fumbles_lost") + pl.col("rushing_fumbles_lost") + pl.col("receiving_fumbles_lost")).alias("fum"))
            .filter(pl.col("attempts") >= 10))
    R = {(r["week"], r["team"], r["player_id"]): r for r in real.iter_rows(named=True)}
    rows = []
    for c in coll:
        s, w, team = c["key"]
        for j, (pid, pos) in enumerate(zip(c["players"], c["position"])):
            r = R.get((w, team, pid))
            act = c["active"][:, j]
            if pos != "QB" or r is None or act.sum() < 20:
                continue
            sim = {k: float(c[k][act, j].mean()) for k in PTS}
            rows.append({"w": w, "pid": pid, **{f"sim_{k}": v for k, v in sim.items()},
                         "real_pass_yd": r["passing_yards"], "real_pass_td": r["passing_tds"], "real_ints": r["passing_interceptions"],
                         "real_rush_yd": r["rushing_yards"], "real_rush_td": r["rushing_tds"], "real_fum": r["fum"],
                         "real_att": r["attempts"], "real_2pt": (r["passing_2pt_conversions"] or 0) + (r["rushing_2pt_conversions"] or 0),
                         "sim_att_share": None})
    d = pl.DataFrame(rows)
    comp = {}
    names = {"pass_yd": "real_pass_yd", "pass_td": "real_pass_td", "ints": "real_ints", "rush_yd": "real_rush_yd", "rush_td": "real_rush_td", "fum": "real_fum"}
    total_bias = 0.0
    for k, rk in names.items():
        sim, real_ = d[f"sim_{k}"].to_numpy(), d[rk].to_numpy().astype(float)
        bias = float(sim.mean() - real_.mean())
        comp[k] = {"sim_mean": float(sim.mean()), "real_mean": float(real_.mean()), "bias": bias, "points_bias": bias * PTS[k]}
        total_bias += bias * PTS[k]
    comp["omitted_2pt_points_bias"] = float(-2 * d["real_2pt"].mean())  # simulator never scores 2-pt conversions
    # team level: is the pass-yard shortfall volume (attempts) or yield (completion rate, yards per completion)?
    ts = (_raw("team_stats").filter((pl.col("season") == season) & (pl.col("season_type") == "REG")).with_columns(_norm("team")))
    T = {(r["week"], r["team"]): r for r in ts.iter_rows(named=True)}
    tm = []
    for c in coll:
        s, w, team = c["key"]
        r = T.get((w, team))
        if r is None:
            continue
        tm.append({"sim_att": float(c["team_att"].mean()), "real_att": r["attempts"], "sim_comp": float(c["team_comp"].mean()), "real_comp": r["completions"],
                   "sim_yd": float(c["team_pass_yd"].mean()), "real_yd": r["passing_yards"], "sim_ptd": float(c["team_pass_td"].mean()),
                   "real_ptd": r["passing_tds"], "sim_rush": float(c["team_rush"].mean()), "real_rush": r["carries"],
                   "sim_ryd": float(c["team_rush_yd"].mean()), "real_ryd": r["rushing_yards"]})
    t = pl.DataFrame(tm)
    team = {k: {"sim": float(t[f"sim_{k}"].mean()), "real": float(t[f"real_{k}"].mean())} for k in ("att", "comp", "yd", "ptd", "rush", "ryd")}
    team["comp_rate"] = {"sim": team["comp"]["sim"] / team["att"]["sim"], "real": team["comp"]["real"] / team["att"]["real"]}
    team["yds_per_comp"] = {"sim": team["yd"]["sim"] / team["comp"]["sim"], "real": team["yd"]["real"] / team["comp"]["real"]}
    out = {**stamp(), "season": season, "n_qb_games": d.height, "team_level": team, "components": comp, "total_points_bias": total_bias,
           "total_incl_2pt": total_bias + comp["omitted_2pt_points_bias"]}
    (settings.data_dir / "runs" / f"qb_diag_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
