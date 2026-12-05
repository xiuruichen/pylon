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
from nflml.eval.calibration import coverage, crps_empirical, randomized_pit
from nflml.eval.metrics import mae, mean_spearman, paired_bootstrap_mae, rmse
from nflml.models.baselines import fit_ecr_curve, fit_vegas, predict_ecr, predict_vegas
from nflml.models.sim.player_engine import fit_engine, simulate_team
from nflml.models.sim.stage1_script import fit_stage1, games_wide, simulate_games

TRAIN_END = 2020
ROSTER_WINDOW = 6


def simulate_season(seasons: list[int], n_sims: int = 1000, seed: int = 11) -> pl.DataFrame:
    """Fit on <= TRAIN_END, simulate `seasons`. Returns per player-game summaries + sample matrix in `.samples`."""
    tg = team_game_table()
    s1 = fit_stage1(tg.filter((pl.col("season") >= 2013) & (pl.col("season") <= TRAIN_END)))
    games = games_wide(tg.filter(pl.col("season").is_in(seasons)))
    rng = np.random.default_rng(seed)
    sim = simulate_games(s1, games, n_sims, rng)

    players = player_game_table()
    others = team_other_shares()
    tt = _raw("team_stats").filter(pl.col("season_type") == "REG").with_columns(_norm("team"))
    tr = lambda d: d.filter((pl.col("season") >= 2013) & (pl.col("season") <= TRAIN_END))
    eng = fit_engine(tr(players), tr(others), tr(tt))

    oth_idx = {(r["season"], r["week"], r["team"]): r for r in others.filter(pl.col("season").is_in(seasons)).iter_rows(named=True)}
    # PRE-GAME roster: players who appeared for the team in its previous ROSTER_WINDOW games, with state as of
    # their last appearance and p_active = appearance rate. Nothing from the target game is used.
    post = [c for c in players.columns if c.endswith("_post")]
    hist = players.select("season", "week", "team", "tg_idx", "player_id", "position", *post).drop_nulls("tg_idx")
    hist = hist.rename({c: c.replace("_post", "_prior") for c in post})
    hist_by_team = {k[0]: g for k, g in hist.group_by(["team"])}
    tidx = {(r["season"], r["week"], r["team"]): r["tg_idx"] for r in
            _raw("team_stats").filter(pl.col("season_type") == "REG").with_columns(_norm("team"))
            .select("season", "week", "team").sort("team", "season", "week")
            .with_columns(pl.int_range(pl.len()).over("team").alias("tg_idx")).iter_rows(named=True)}
    recs, samples = [], []
    for gi, g in enumerate(games.iter_rows(named=True)):
        for side, team in (("h", g["home"]), ("a", g["away"])):
            key = (g["season"], g["week"], team)
            if key not in tidx or key not in oth_idx or team not in hist_by_team:
                continue
            n = tidx[key]
            win = hist_by_team[team].filter((pl.col("tg_idx") < n) & (pl.col("tg_idx") >= n - ROSTER_WINDOW))
            if win.height == 0:
                continue
            cnt = win.group_by("player_id").len().rename({"len": "n_app"})
            rows = (win.sort("tg_idx").group_by("player_id", maintain_order=True).last()
                    .join(cnt, on="player_id")
                    .with_columns((pl.col("n_app") / min(ROSTER_WINDOW, n)).clip(0.05, 1.0).alias("p_active"))
                    .sort("player_id"))
            sd = sim[side]
            ppr, active = simulate_team(eng, rows, oth_idx[key], sd["dropbacks"][:, gi].astype(int),
                                        (sd["plays"][:, gi] - sd["dropbacks"][:, gi]).astype(int),
                                        sd["tds"][:, gi].astype(int), rng)
            # conditional on playing: resample each player's ACTIVE sims back to n_sims
            cond = np.empty_like(ppr)
            for j in range(ppr.shape[1]):
                col = ppr[active[:, j], j]
                cond[:, j] = rng.choice(col, size=n_sims) if col.size else np.nan
            samples.append(cond)
            recs.append(rows.select(pl.lit(g["season"]).cast(pl.Int32).alias("season"),
                                    pl.lit(g["week"]).cast(pl.Int32).alias("week"), pl.lit(team).alias("team"), "player_id", "position"))
    meta = pl.concat(recs)
    mat = np.concatenate(samples, axis=1)  # (S, n_player_games)
    meta = meta.with_columns(pl.Series("sim", np.nanmean(mat, axis=0))).with_columns(pl.col("sim").fill_nan(None))
    meta.samples = mat  # type: ignore[attr-defined]
    return meta, eng


def run_sim_ladder(n_sims: int = 1000) -> dict:
    meta, eng = simulate_season(VALIDATION, n_sims)
    df = attach_ecr(build_dataset())
    vegas = fit_vegas(df.filter(pl.col("season").is_in(list(TRAIN))))
    curves = fit_ecr_curve(df.filter(pl.col("season").is_in(ECR_CURVE)))
    df = df.with_columns(predict_vegas(df, vegas), predict_ecr(df, curves))
    mat = meta.samples
    meta = meta.with_row_index("_i")
    ev = df.filter(pl.col("season").is_in(VALIDATION)).join(meta.drop("position"), on=["season", "week", "player_id", "team"], how="inner")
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
        "run_at": datetime.now(timezone.utc).isoformat(), "split": "VALIDATION", "seasons": VALIDATION,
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
    (out / f"sim_ladder_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(result, indent=2, default=float))
    return result
