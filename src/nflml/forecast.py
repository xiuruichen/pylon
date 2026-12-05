"""Live weekly forecasts for UNPLAYED games (production model: stacker v2).

Pipeline: layered simulator (fit through last season) -> per-position linear stack with calibrated consensus, consensus rank and
rolling form -> P(active) model (injury report, practice, role, consensus) -> conformal bands from earlier held-out residuals.

Train/serve consistency (checked by tests/integration/test_live_consistency.py): the live feature frame is built exactly like the
walk-forward training table. In particular the simulator runs WITHOUT the old injury-status override (the learned P(active) model
handles injuries), and the consensus curve is fit on earlier seasons' rows of that same table. Everything uses only information
available before kickoff.
"""
import json
import shutil
from datetime import datetime, timezone

import numpy as np
import polars as pl

from nflml.backtest.dataset import _raw, attach_ecr, build_dataset, team_games
from nflml.backtest.sim_ladder import simulate_season
from nflml.backtest.walkforward import FINAL
from nflml.config import ROOT, settings
from nflml.models.active import ActiveModel, add_features
from nflml.models.baselines import fit_ecr_curve, predict_ecr
from nflml.models.stacker_v2 import StackerV2, apply_bands, residual_quantiles
from nflml.tracking.provenance import stamp

P_BY_STATUS = {"Out": 0.0, "Doubtful": 0.1, "Questionable": 0.75}   # display only
HIST_BINS = 24
MODEL_VERSION = "stacker-v2"
DESIGN = "A_lin_v1"                      # frozen in the pre-registration; the four designs are tied (docs/results/stacker_v2.md)
ARCHIVE = ROOT / "forecasts" / "live"   # immutable prospective record: never overwritten, sha256 in SHA256SUMS
RESIDUALS = settings.data_dir / "predictions" / "conformal_residuals.parquet"


def forecast_filename(season: int, week: int, model: str = MODEL_VERSION) -> str:
    return f"forecast_{season}_w{week:02d}_{model}.json"


def assert_not_archived(season: int, week: int, archive=ARCHIVE, model: str = MODEL_VERSION) -> None:
    """Refuse to regenerate a (season, week, model) whose forecast is already archived; other models' records do not block."""
    hit = archive / forecast_filename(season, week, model)
    if hit.exists():
        raise RuntimeError(f"Week {week} of {season} is already archived for {model} ({hit.name}); the archive is immutable.")


def require_stacker_inputs(saved, allow_blend: bool = False) -> str:
    """Return the stack source label; fail loudly (not silently degrade) when the training table is missing."""
    if saved.exists():
        return MODEL_VERSION
    if allow_blend:
        return "blend-fallback"
    raise FileNotFoundError(f"{saved} is missing, so the stacker cannot be trained. Run `nflml walkforward` or pass allow_blend=True.")


def archive_forecast(path, archive=ARCHIVE) -> str:
    """Copy a forecast into the immutable archive and record its sha256."""
    import hashlib

    archive.mkdir(parents=True, exist_ok=True)
    dest = archive / path.name
    if dest.exists():
        raise RuntimeError(f"{dest.name} already archived.")
    shutil.copyfile(path, dest)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    with open(archive / "SHA256SUMS", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{digest} *{dest.name}\n")
    return digest


def next_week() -> tuple[int, int]:
    s = _raw("schedules").filter((pl.col("game_type") == "REG") & pl.col("home_score").is_null() & pl.col("spread_line").is_not_null())
    r = s.sort("season", "week").row(0, named=True)
    return int(r["season"]), int(r["week"])


def injury_status(season: int, week: int) -> dict:
    inj = _raw("injuries").filter((pl.col("season") == season) & (pl.col("week") == week) & pl.col("report_status").is_in(list(P_BY_STATUS)))
    return {r["gsis_id"]: r["report_status"] for r in inj.iter_rows(named=True)}


def live_frame(season: int, week: int, n_sims: int = 1000, train: pl.DataFrame | None = None):
    """Feature frame for the target week, built like the walk-forward table. Returns (frame, simulator meta)."""
    meta, _ = simulate_season([season], n_sims, train_end=season - 1, allow_test=True, future=(season, week))  # no injury override
    hist_all = build_dataset()
    if train is not None:   # same table the stacker trains on: earlier seasons only
        prior = train.filter((pl.col("season") < season) & pl.col("played") & pl.col("ecr_rank").is_not_null()).with_columns(
            pl.col("ppr_actual").alias("ppr_points"))
    else:                   # blend-fallback path only
        prior = attach_ecr(hist_all).filter((pl.col("season") < season) & pl.col("ppr_points").is_not_null() & pl.col("ecr_rank").is_not_null())
    curves = fit_ecr_curve(prior)
    ctx = team_games().filter((pl.col("season") == season) & (pl.col("week") == week)).select("team", "gameday", "implied_pts", "team_spread")
    with np.errstate(all="ignore"):
        sd = np.nanstd(meta.samples, axis=0)
    idx = meta.with_row_index("_i")["_i"].to_numpy()
    m = meta.with_row_index("_i").join(ctx, on="team", how="left").with_columns(
        pl.col("sim").cast(pl.Float64), pl.Series("sim_sd", sd[idx]))
    m = attach_ecr(m)
    m = m.with_columns(predict_ecr(m, curves).alias("ecr_wf"))
    l0 = hist_all.sort("player_id", "season", "week").with_columns(
        pl.col("ppr_points").ewm_mean(half_life=4.0, ignore_nulls=True, min_samples=1).over("player_id").alias("l0")
    ).group_by("player_id").agg(pl.col("l0").last())
    m = m.join(l0, on="player_id", how="left")
    names = _raw("ff_playerids").select(pl.col("gsis_id").alias("player_id"), "name").drop_nulls().unique("player_id")
    return m.join(names, on="player_id", how="left").sort("_i"), meta


def forecast_core(season: int, week: int, n_sims: int, train: pl.DataFrame | None, resid: pl.DataFrame | None, stack_source: str) -> dict:
    """The whole forecast as a dict, with the training rows and residual pool passed in (so a replay can restrict both to the past)."""
    trained = stack_source == MODEL_VERSION
    status = injury_status(season, week)
    m, meta = live_frame(season, week, n_sims, train)
    S = meta.samples

    if trained:
        stack = StackerV2(DESIGN).fit(train).predict(m)
        p_model = ActiveModel().fit(add_features(train.filter(pl.col("sim").is_not_null()))).predict(add_features(m))
        rq = residual_quantiles(resid) if resid is not None and resid.height else None
        m = apply_bands(m, stack, rq) if rq else m.with_columns(pl.Series("stack_pred", stack))
    else:
        stack = np.where(m["ecr_wf"].is_null().to_numpy(), m["sim"].to_numpy(), (m["sim"].to_numpy() + m["ecr_wf"].fill_null(0).to_numpy()) / 2)
        p_model = m["p_active"].to_numpy()
        m = m.with_columns(pl.Series("stack_pred", stack))
    m = m.with_columns(pl.Series("p_model", p_model))

    players = []
    for r in m.iter_rows(named=True):
        col = S[:, r["_i"]]
        col = col[~np.isnan(col)]
        if col.size == 0:
            continue
        hi = float(max(np.quantile(col, 0.995), 5.0))
        hist_c, _ = np.histogram(col, bins=HIST_BINS, range=(0, hi))
        sim_mean = float(col.mean())
        ecr_pts = r["ecr_wf"]
        blend = sim_mean if ecr_pts is None else (sim_mean + float(ecr_pts)) / 2
        band = {k: (None if r.get(k) is None or (isinstance(r.get(k), float) and np.isnan(r.get(k))) else float(r[k]))
                for k in ("lo50", "hi50", "lo80", "hi80", "lo90", "hi90", "lo95", "hi95")}
        players.append({
            "id": r["player_id"], "name": r["name"] or r["player_id"], "team": r["team"], "opp": r["opp"], "pos": r["position"],
            "p_active": float(r["p_model"]), "p_active_rate": float(r["p_active"]), "status": status.get(r["player_id"]),
            "sim_if_plays": sim_mean, "q05": float(np.quantile(col, .05)), "q25": float(np.quantile(col, .25)),
            "q50": float(np.quantile(col, .5)), "q75": float(np.quantile(col, .75)), "q95": float(np.quantile(col, .95)),
            "hist": hist_c.tolist(), "hist_max": hi,
            "ecr_rank": None if r["ecr_rank"] is None else float(r["ecr_rank"]), "ecr_pts": None if ecr_pts is None else float(ecr_pts),
            "blend": blend, "stack": float(r["stack_pred"]), "expected": float(r["stack_pred"]) * float(r["p_model"]),
            "band": band, "tgt_share": r["tgt_share_prior"], "carry_share": r["carry_share_prior"],
        })
    out = {**stamp(), "generated_at": datetime.now(timezone.utc).isoformat(), "season": season, "week": week, "n_sims": n_sims,
           "model_version": MODEL_VERSION, "stack_source": stack_source, "design": DESIGN if trained else None,
           "games": meta.games, "players": players,
           "notes": ["Points are PPR. 'stack' = per-position stack of simulator, calibrated consensus, consensus rank and rolling form (walk-forward MAE 4.47 vs 4.73 for calibrated consensus, 2024-2026, exploratory). 'band' = conformal intervals from earlier held-out residuals (coverage 50/80/90/95 -> 50.3/80.0/89.1/94.2%).",
                     "p_active is a learned probability (injury report, practice, role, consensus rank; AUC 0.91 walk-forward). 'expected' = stack x p_active. 'status' is the raw injury designation, shown for reference.",
                     "QB/RB/WR only. Forecasts condition on pre-game information only."]}
    return out


def forecast_week(n_sims: int = 1000, season: int | None = None, week: int | None = None, out_dir=None,
                  archive: bool = False, allow_blend: bool = False, archive_dir=ARCHIVE) -> dict:
    season, week = (season, week) if season and week else next_week()
    assert_not_archived(season, week, archive_dir)
    stack_source = require_stacker_inputs(FINAL, allow_blend)
    trained = stack_source == MODEL_VERSION
    train = pl.read_parquet(FINAL) if trained else None
    resid = pl.read_parquet(RESIDUALS) if trained and RESIDUALS.exists() else None
    out = forecast_core(season, week, n_sims, train, resid, stack_source)
    d = out_dir or ROOT / "dashboard" / "data"
    d.mkdir(parents=True, exist_ok=True)
    path = d / forecast_filename(season, week)
    path.write_text(json.dumps(out, default=float), encoding="utf-8")
    if archive:
        out["archive_sha256"] = archive_forecast(path, archive_dir)
    return out
