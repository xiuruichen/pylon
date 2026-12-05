"""Score a forecast against realized results: the genuinely prospective record (and, via replay, a mock-live record).

Rules (fixed in the pre-registration): only games whose gameday is strictly after the forecast's generation date are scored (so a
forecast written after a game kicked off can never be credited for it); players are scored if they played; the primary comparison is
the stack versus the calibrated consensus points stored in the forecast file; the unconditional comparison uses 0 for players who did not play.
"""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.dataset import _norm, _raw
from nflml.backtest.walkforward import played_table
from nflml.config import ROOT
from nflml.eval.metrics import paired_bootstrap_mae

ARCHIVE = ROOT / "forecasts" / "live"
SCORES = ARCHIVE / "scores"


def load_forecast(season: int, week: int, model: str = "stacker-v2") -> dict:
    name = f"forecast_{season}_w{week:02d}.json" if model == "stacker-v1" else f"forecast_{season}_w{week:02d}_{model}.json"   # v1 predates model suffixes
    return json.loads((ARCHIVE / name).read_text(encoding="utf-8"))


def score_forecast(f: dict, season: int, week: int, model: str) -> tuple[dict, pl.DataFrame | None]:
    """Score one forecast dict. Returns (summary, player rows used) -- rows are None when nothing is scorable yet."""
    gen_date = datetime.fromisoformat(f["generated_at"]).date()
    sched = _raw("schedules").filter((pl.col("season") == season) & (pl.col("week") == week) & (pl.col("game_type") == "REG")).with_columns(
        _norm("home_team"), _norm("away_team"), pl.col("gameday").str.to_date())
    listed = {(g["home"], g["away"]) for g in f["games"]}
    games = sched.filter(pl.struct("home_team", "away_team").map_elements(lambda r: (r["home_team"], r["away_team"]) in listed, return_dtype=pl.Boolean))
    eligible = games.filter(pl.col("gameday") > pl.lit(gen_date)).filter(pl.col("home_score").is_not_null())     # kicked off after archive, and finished
    teams = set(eligible["home_team"].to_list()) | set(eligible["away_team"].to_list())
    if not teams:
        return {"season": season, "week": week, "model": model, "status": "no completed eligible games yet", "n_games_eligible": 0}, None
    played = played_table().filter((pl.col("season") == season) & (pl.col("week") == week)).select("team", "player_id", "played")
    stats = (_raw("player_stats").filter((pl.col("season") == season) & (pl.col("week") == week) & (pl.col("season_type") == "REG"))
             .with_columns(_norm("team")).select("team", "player_id", pl.col("fantasy_points_ppr").alias("actual")))
    rows = pl.DataFrame(f["players"], infer_schema_length=None)
    if "band" in rows.columns:
        rows = rows.with_columns(pl.col("band").struct.field("lo90").alias("lo90"), pl.col("band").struct.field("hi90").alias("hi90"))
    else:                                    # v1 had no calibrated bands; fall back to its raw simulator quantiles
        rows = rows.with_columns(pl.col("q05").alias("lo90"), pl.col("q95").alias("hi90"))
    if "p_active_rate" not in rows.columns:  # v1's p_active already was the appearance rate
        rows = rows.with_columns(pl.col("p_active").alias("p_active_rate"))
    if "expected" not in rows.columns:
        rows = rows.with_columns((pl.col("stack") * pl.col("p_active")).alias("expected"))
    d = (rows.filter(pl.col("team").is_in(list(teams))).rename({"id": "player_id"})
         .join(played, on=["team", "player_id"], how="left").join(stats, on=["team", "player_id"], how="left")
         .with_columns(pl.col("played").fill_null(False), pl.lit(season).alias("season"), pl.lit(week).alias("week"),
                       pl.col("actual").fill_null(0.0).alias("ppr_points")))
    d = d.with_columns((pl.col("ecr_pts") * pl.col("p_active_rate")).alias("ecr_unc"), pl.col("expected").alias("stack_unc"),
                       pl.col("stack").alias("stack_cond"), pl.col("ecr_pts").alias("ecr_cond"), pl.col("sim_if_plays").alias("sim_cond"))
    cond = d.filter(pl.col("played") & pl.col("ecr_cond").is_not_null())
    y = cond["ppr_points"].to_numpy()
    out = {"season": season, "week": week, "model": model, "generated_at": f["generated_at"], "forecast_git_sha": f["git_sha"],
           "n_games_eligible": eligible.height, "n_players_scored_conditional": cond.height, "n_players_scored_unconditional": d.height}
    if cond.height:
        out["conditional_mae"] = {c: float(np.mean(np.abs(cond[c].to_numpy() - y))) for c in ("stack_cond", "ecr_cond", "sim_cond")}
        out["coverage_90"] = float(((cond["ppr_points"] >= cond["lo90"]) & (cond["ppr_points"] <= cond["hi90"])).mean())
    u = d.filter(pl.col("ecr_cond").is_not_null())
    yu = u["ppr_points"].to_numpy()
    out["unconditional_mae"] = {"stack_x_p_active": float(np.mean(np.abs(u["stack_unc"].to_numpy() - yu))),
                                "consensus_x_appearance_rate": float(np.mean(np.abs(u["ecr_unc"].to_numpy() - yu)))}
    return out, d


ROW_COLS = ["season", "week", "player_id", "team", "pos", "played", "ppr_points", "stack_cond", "ecr_cond", "sim_cond", "lo90", "hi90", "stack_unc", "ecr_unc"]


def score_week(season: int, week: int, model: str = "stacker-v2") -> dict:
    out, rows = score_forecast(load_forecast(season, week, model), season, week, model)
    SCORES.mkdir(parents=True, exist_ok=True)
    (SCORES / f"score_{season}_w{week:02d}_{model}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    if rows is not None:   # persisted so the pre-registered POOLED comparison can be computed later without re-deriving anything
        (SCORES / f"rows_{season}_w{week:02d}_{model}.json").write_text(json.dumps(rows.select(ROW_COLS).to_dicts(), default=float), encoding="utf-8")
    return out


def pool_scores(season: int = 2026, model: str = "stacker-v2", weeks: tuple[int, int] = (13, 18)) -> dict:
    """The pre-registered primary comparison: pooled over scored holdout weeks, paired bootstrap with whole weeks as blocks."""
    files = sorted(SCORES.glob(f"rows_{season}_w*_{model}.json"))
    files = [f for f in files if weeks[0] <= int(f.stem.split("_w")[1].split("_")[0]) <= weeks[1]]
    if not files:
        return {"season": season, "model": model, "weeks_scored": 0, "status": "no scored weeks yet"}
    d = pl.concat([pl.DataFrame(json.loads(f.read_text(encoding="utf-8")), infer_schema_length=None) for f in files], how="diagonal_relaxed")
    cond = d.filter(pl.col("played") & pl.col("ecr_cond").is_not_null())
    y = cond["ppr_points"].to_numpy()
    unc = d.filter(pl.col("ecr_cond").is_not_null())
    yu = unc["ppr_points"].to_numpy()
    out = {"season": season, "model": model, "weeks_scored": len(files), "weeks": sorted(d["week"].unique().to_list()),
           "conditional_rows": cond.height,
           "conditional_mae": {c: float(np.mean(np.abs(cond[c].to_numpy() - y))) for c in ("stack_cond", "ecr_cond", "sim_cond")},
           "mae_diff_ci95": {"stack_minus_consensus": list(paired_bootstrap_mae(cond, "stack_cond", "ecr_cond")),
                             "stack_minus_simulator": list(paired_bootstrap_mae(cond, "stack_cond", "sim_cond"))},
           "coverage_90": float(((cond["ppr_points"] >= cond["lo90"]) & (cond["ppr_points"] <= cond["hi90"])).mean()),
           "unconditional_mae": {"stack_x_p_active": float(np.mean(np.abs(unc["stack_unc"].to_numpy() - yu))),
                                 "consensus_x_appearance_rate": float(np.mean(np.abs(unc["ecr_unc"].to_numpy() - yu)))},
           "note": "with only a few weeks the week-clustered interval is wide; report whatever it shows (pre-registration decision rule)"}
    (SCORES / f"pooled_{season}_{model}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
