"""Run the full layered simulator on a season and score it on the same universe as the ladder rungs."""
import json
from datetime import datetime, timezone

import numpy as np
import polars as pl

from nflml.backtest.dataset import _norm, _raw, attach_ecr, build_dataset
from nflml.backtest.player_dataset import player_game_table, team_other_shares
from nflml.backtest.runner import ECR_CURVE, RUNGS, TRAIN, VALIDATION
from nflml.backtest.team_dataset import team_game_table
from nflml.config import settings
from nflml.tracking.locks import assert_not_test
from nflml.tracking.provenance import stamp
from nflml.eval.calibration import coverage, crps_empirical, randomized_pit
from nflml.eval.metrics import mae, mean_spearman, paired_bootstrap_mae, rmse
from nflml.models.baselines import fit_ecr_curve, fit_vegas, predict_ecr, predict_vegas
from nflml.backtest.rosters import build_rosters
from nflml.models.sim.player_engine import _solve_kappa, fit_engine, simulate_team
from nflml.models.usage import UsageModel
from nflml.models.sim.stage1_script import fit_stage1, games_wide, simulate_games

TRAIN_END = 2020
ROSTER_WINDOW = 6


def simulate_season(seasons: list[int], n_sims: int = 1000, seed: int = 11, oracle_level: int = 0,
                    train_end: int = TRAIN_END, half_life: float = 3.0, use_usage: bool = False, allow_test: bool = False,
                    future: tuple[int, int] | None = None, p_active_override: dict | None = None,
                    collect: list | None = None):
    """Fit on <= train_end, simulate `seasons`. Returns per player-game summaries (+ aligned sims as attributes).

    use_usage=True replaces EWMA target/carry share priors with the learned UsageModel (fit <= train_end).
    """
    assert_not_test(seasons, allow_test)
    tg = team_game_table(future)
    fut_tg = tg.filter((pl.col('season') == future[0]) & (pl.col('week') == future[1]) & pl.col('pts').is_null()) if future else None
    s1 = fit_stage1(tg.filter((pl.col("season") >= 2013) & (pl.col("season") <= train_end)))
    games = games_wide(tg.filter(pl.col("season").is_in(seasons)))
    if future:
        games = games.filter((pl.col("week") == future[1]) & pl.col("h_pts").is_null())
    rng = np.random.default_rng(seed)
    sim = simulate_games(s1, games, n_sims, rng)

    players = player_game_table(half_life)
    others = team_other_shares(half_life, fut_tg)
    tt = _raw("team_stats").filter(pl.col("season_type") == "REG").with_columns(_norm("team"))
    tr = lambda d: d.filter((pl.col("season") >= 2013) & (pl.col("season") <= train_end))
    eng = fit_engine(tr(players), tr(others), tr(tt))

    oth_idx = {(r["season"], r["week"], r["team"]): r for r in others.filter(pl.col("season").is_in(seasons)).iter_rows(named=True)}
    ros = build_rosters(players, tg, sorted(set(range(2014, train_end + 1)) | set(seasons)), fut_tg)
    if use_usage:
        hold = ros.filter(pl.col("season") == train_end)
        um_k = UsageModel().fit(ros.filter((pl.col("season") < train_end)))
        hp = um_k.predict(hold).filter(pl.col("played") & pl.col("position").is_in(["RB", "WR"]) & (pl.col("tgt_share_model") > 0.05))
        n_t = float(others.filter(pl.col("season") <= train_end)["t_tgt"].mean())
        eng.kappa_tgt = _solve_kappa(hp["tgt_share"].to_numpy(), hp["tgt_share_model"].to_numpy().clip(0.01, 0.99), np.full(hp.height, n_t))
        hc = um_k.predict(hold).filter(pl.col("played") & (pl.col("carry_share_model") > 0.1))
        n_c = float(others.filter(pl.col("season") <= train_end)["t_car"].mean())
        eng.kappa_car = _solve_kappa(hc["carry_share"].to_numpy(), hc["carry_share_model"].to_numpy().clip(0.01, 0.99), np.full(hc.height, n_c))
        um = UsageModel().fit(ros.filter(pl.col("season") <= train_end))
        ev_ros = um.predict(ros.filter(pl.col("season").is_in(seasons))).with_columns(
            pl.col("tgt_share_model").alias("tgt_share_prior"), pl.col("carry_share_model").alias("carry_share_prior"))
    else:
        ev_ros = ros.filter(pl.col("season").is_in(seasons))
    if p_active_override:
        ev_ros = ev_ros.with_columns(pl.col("p_active").map_elements(lambda v: v, return_dtype=pl.Float64)) if False else ev_ros.with_columns(
            pl.struct(["player_id", "p_active"]).map_elements(lambda r: p_active_override.get(r["player_id"], r["p_active"]), return_dtype=pl.Float64).alias("p_active"))
    by_key = {k: g.sort("player_id") for k, g in ev_ros.group_by(["season", "week", "team"])}
    real_tg = {(r["season"], r["week"], r["team"]): r for r in tg.filter(pl.col("season").is_in(seasons)).iter_rows(named=True)}
    real_pl = {k: g for k, g in players.filter(pl.col("season").is_in(seasons)).group_by(["season", "week", "team"])}
    recs, samples, raws, acts = [], [], [], []
    for gi, g in enumerate(games.iter_rows(named=True)):
        for side, team in (("h", g["home"]), ("a", g["away"])):
            key = (g["season"], g["week"], team)
            if key not in by_key or key not in oth_idx:
                continue
            rows = by_key[key]
            sd = sim[side]
            D, R, T = sd["dropbacks"][:, gi].astype(int), (sd["plays"][:, gi] - sd["dropbacks"][:, gi]).astype(int), sd["tds"][:, gi].astype(int)
            oracle = None
            if oracle_level >= 1:  # ORACLE (diagnostic only): realized team script
                rt = real_tg[key]
                D, R, T = (np.full(n_sims, rt["dropbacks"]), np.full(n_sims, rt["plays"] - rt["dropbacks"]), np.full(n_sims, rt["tds"]))
            if oracle_level >= 2:
                got = {r["player_id"]: r for r in real_pl[key].iter_rows(named=True)} if key in real_pl else {}
                z = lambda c: np.array([got[p][c] if p in got and got[p][c] is not None else 0 for p in rows["player_id"]], dtype=float)
                o = oth_idx[key]
                tg_r, car_r = z("targets"), z("carries")
                oracle = {"level": oracle_level, "played": np.array([p in got for p in rows["player_id"]]),
                          "tgt": np.append(tg_r, max(o["t_tgt"] - tg_r.sum(), 0)), "car": np.append(car_r, max(o["t_car"] - car_r.sum(), 0)),
                          "rec": z("receptions"), "recyd": z("receiving_yards"), "rushyd": z("rushing_yards"),
                          "recyd_o": max(o["t_yds"] - z("receiving_yards").sum(), 0)}
            comp: list | None = [] if collect is not None else None
            ppr, active = simulate_team(eng, rows, oth_idx[key], D, R, T, rng, oracle, collect=comp)
            if collect is not None:  # diagnostics: attach identity to the component arrays
                collect.append({**comp[0], "key": key, "players": rows["player_id"].to_list(),
                                "position": rows["position"].to_list(), "active": active})
            # conditional on playing: resample each player's ACTIVE sims back to n_sims
            raws.append(ppr); acts.append(active)
            cond = np.empty_like(ppr)
            for j in range(ppr.shape[1]):
                col = ppr[active[:, j], j]
                cond[:, j] = rng.choice(col, size=n_sims) if col.size else np.nan
            samples.append(cond)
            recs.append(rows.select(pl.lit(g["season"]).cast(pl.Int32).alias("season"),
                                    pl.lit(g["week"]).cast(pl.Int32).alias("week"), pl.lit(team).alias("team"),
                                    pl.lit(g["away"] if side == "h" else g["home"]).alias("opp"), "player_id", "position",
                                    "p_active", "tgt_share_prior", "carry_share_prior", "att_share_prior"))
    ginfo = []
    for gi, g in enumerate(games.iter_rows(named=True)):
        h, a = sim["h"], sim["a"]
        win = (h["pts"][:, gi] > a["pts"][:, gi]).mean() + 0.5 * (h["pts"][:, gi] == a["pts"][:, gi]).mean()
        ginfo.append({"season": g["season"], "week": g["week"], "home": g["home"], "away": g["away"], "spread": g["spread"],
                      "total": g["total_line"], "pts_home": float(h["pts"][:, gi].mean()), "pts_away": float(a["pts"][:, gi].mean()),
                      "p_home_win": float(win), "pass_rate_home": float((h["dropbacks"][:, gi] / h["plays"][:, gi]).mean()),
                      "pass_rate_away": float((a["dropbacks"][:, gi] / a["plays"][:, gi]).mean()),
                      "plays_home": float(h["plays"][:, gi].mean()), "plays_away": float(a["plays"][:, gi].mean())})
    meta = pl.concat(recs)
    mat = np.concatenate(samples, axis=1)  # (S, n_player_games)
    meta = meta.with_columns(pl.Series("sim", np.nanmean(mat, axis=0))).with_columns(pl.col("sim").fill_nan(None))
    meta.samples = mat  # marginal-only: per-player resampled, NOT aligned across players
    meta.raw = np.concatenate(raws, axis=1)  # aligned sim index, zeros where inactive
    meta.active = np.concatenate(acts, axis=1)
    meta.games = ginfo
    return meta, eng


def run_sim_ladder(n_sims: int = 1000, use_usage: bool = False) -> dict:
    meta, eng = simulate_season(VALIDATION, n_sims, use_usage=use_usage)
    df = attach_ecr(build_dataset())
    vegas = fit_vegas(df.filter(pl.col("season").is_in(list(TRAIN))))
    curves = fit_ecr_curve(df.filter(pl.col("season").is_in(ECR_CURVE)))
    df = df.with_columns(predict_vegas(df, vegas), predict_ecr(df, curves))
    mat = meta.samples
    meta = meta.with_row_index("_i")
    ev = df.filter(pl.col("season").is_in(VALIDATION)).join(meta.select("season", "week", "player_id", "team", "sim", "_i"), on=["season", "week", "player_id", "team"], how="inner")
    ev = ev.drop_nulls([*RUNGS, "sim", "ppr_points"])
    assert ev.select("season", "week", "player_id").is_duplicated().sum() == 0, "duplicate eval rows"
    idx = ev["_i"].to_numpy()
    sims = mat[:, idx]
    y = ev["ppr_points"].to_numpy()
    rungs = [*RUNGS, "sim"]
    board = {r: {"mae": mae(y, ev[r].to_numpy()), "rmse": rmse(y, ev[r].to_numpy()), "spearman": mean_spearman(ev, r)} for r in rungs}
    rng = np.random.default_rng(0)
    pit = randomized_pit(sims, y, rng)
    result = {
        **stamp(), "use_usage": use_usage, "run_at": datetime.now(timezone.utc).isoformat(), "split": "VALIDATION", "seasons": VALIDATION,
        "n_rows": ev.height, "n_sims": n_sims, "leaderboard": board,
        "mae_diff_ci95": {f"{a}_minus_{b}": paired_bootstrap_mae(ev, a, b) for a, b in [("sim", "ecr"), ("sim", "l0"), ("sim", "vegas_naive")]},
        "sim_distribution": {"crps": float(crps_empirical(sims, y).mean()), "cov50": coverage(pit, .5),
                             "cov80": coverage(pit, .8), "cov95": coverage(pit, .95),
                             "pit_hist": np.histogram(pit, bins=10, range=(0, 1))[0].tolist()},
        "by_position_mae": {p[0]: {r: mae(g["ppr_points"].to_numpy(), g[r].to_numpy()) for r in rungs} for p, g in ev.group_by("position")},
        "engine": {k: (v if not isinstance(v, dict) else {kk: round(vv, 4) for kk, vv in v.items()}) for k, v in eng.__dict__.items()},
    }
    out = settings.data_dir / "runs"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"sim_ladder{'_usage' if use_usage else ''}_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(result, indent=2, default=float))
    return result


def run_ablation(n_sims: int = 300) -> dict:
    """Oracle ablations: replace simulated stages with realized values to see where error lives."""
    df = attach_ecr(build_dataset())
    vegas = fit_vegas(df.filter(pl.col("season").is_in(list(TRAIN))))
    curves = fit_ecr_curve(df.filter(pl.col("season").is_in(ECR_CURVE)))
    df = df.with_columns(predict_vegas(df, vegas), predict_ecr(df, curves))
    names = {0: "full sim (no oracle)", 1: "+ true team script", 2: "+ true roster (who played)", 3: "+ true usage (targets, carries)", 4: "+ true catches/yards"}
    out = {}
    base_ev = None
    for lvl in range(5):
        meta, _ = simulate_season(VALIDATION, n_sims, oracle_level=lvl)
        meta = meta.rename({"sim": f"sim{lvl}"}).select("season", "week", "player_id", "team", f"sim{lvl}")
        meta = meta.with_columns(pl.col(f"sim{lvl}").cast(pl.Float64))
        df = df.join(meta, on=["season", "week", "player_id", "team"], how="left") if False else df
        out[lvl] = meta
    ev = df.filter(pl.col("season").is_in(VALIDATION))
    for lvl, meta in out.items():
        ev = ev.join(meta.select("season", "week", "player_id", "team", f"sim{lvl}"), on=["season", "week", "player_id", "team"], how="inner")
    ev = ev.drop_nulls([*RUNGS, "ppr_points", *[f"sim{l}" for l in range(5)]])
    assert ev.select("season", "week", "player_id").is_duplicated().sum() == 0
    y = ev["ppr_points"].to_numpy()
    rows = {}
    for r in RUNGS:
        rows[r] = {"mae": mae(y, ev[r].to_numpy()), "rmse": rmse(y, ev[r].to_numpy()), "spearman": mean_spearman(ev, r)}
    for lvl in range(5):
        c = f"sim{lvl}"
        rows[names[lvl]] = {"mae": mae(y, ev[c].to_numpy()), "rmse": rmse(y, ev[c].to_numpy()), "spearman": mean_spearman(ev, c)}
    res = {**stamp(), "n_rows": ev.height, "n_sims": n_sims, "seasons": VALIDATION, "table": rows}
    d = settings.data_dir / "runs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"ablation_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(res, indent=2, default=float))
    return res
