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
        out["conditional_mae_diff_stack_minus_ecr"] = list(paired_bootstrap_mae(cond, "stack_cond", "ecr_cond")) if cond.height > 20 else None
        out["coverage_90"] = float(((cond["ppr_points"] >= cond["lo90"]) & (cond["ppr_points"] <= cond["hi90"])).mean())
    u = d.filter(pl.col("ecr_cond").is_not_null())
    yu = u["ppr_points"].to_numpy()
    out["unconditional_mae"] = {"stack_x_p_active": float(np.mean(np.abs(u["stack_unc"].to_numpy() - yu))),
                                "consensus_x_appearance_rate": float(np.mean(np.abs(u["ecr_unc"].to_numpy() - yu)))}
    return out, d


def score_week(season: int, week: int, model: str = "stacker-v2") -> dict:
    out, _ = score_forecast(load_forecast(season, week, model), season, week, model)
    SCORES.mkdir(parents=True, exist_ok=True)
    (SCORES / f"score_{season}_w{week:02d}_{model}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
