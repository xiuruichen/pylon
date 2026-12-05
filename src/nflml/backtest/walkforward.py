"""T1 foundation: walk-forward prediction table with an ANNUAL REFIT.

For each season s the simulator (Stage 1-3) is refit through s-1 (train_end = s-1) and run on every played game of s,
so each row is a genuinely out-of-sample forecast from the model that would have been live that year. Downstream work
(stacker v2, calibrated intervals, P(active) evaluation) iterates on this one table instead of re-simulating.

One row per ROSTERED player-game (including players who did not play). Per-season parquet files make the build
resumable after an interruption.
"""
import json
import time
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.dataset import _norm, _raw, attach_ecr, build_dataset, team_games
from nflml.backtest.runner import TRAIN
from nflml.backtest.sim_ladder import simulate_season
from nflml.config import settings
from nflml.models.baselines import fit_ecr_curve, fit_vegas, predict_ecr, predict_vegas
from nflml.tracking.provenance import stamp

OUT_DIR = settings.data_dir / "predictions" / "wf"
FINAL = settings.data_dir / "predictions" / "ev_walkforward.parquet"
SEASONS = list(range(2020, 2027))
L0_HALF_LIFE = 4.0


def played_table() -> pl.DataFrame:
    """(season, week, team, player_id) -> played, from offense snaps > 0 unioned with having a stat line."""
    ids = _raw("ff_playerids").select("pfr_id", pl.col("gsis_id").alias("player_id")).drop_nulls().unique("pfr_id")
    snaps = (
        _raw("snap_counts").filter((pl.col("game_type") == "REG") & (pl.col("offense_snaps") > 0)).with_columns(_norm("team"))
        .join(ids.rename({"pfr_id": "pfr_player_id"}), on="pfr_player_id", how="inner")
        .select(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "team", "player_id")
    )
    stats = (
        _raw("player_stats").filter(pl.col("season_type") == "REG").with_columns(_norm("team"))
        .select(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "team", "player_id")
    )
    return pl.concat([snaps, stats]).unique().with_columns(pl.lit(True).alias("played"))


def l0_history() -> pl.DataFrame:
    """EWMA of a player's points AFTER each of his games, keyed so that a later game can look up strictly earlier state."""
    h = build_dataset().select("player_id", "season", "week", "ppr_points").sort("player_id", "season", "week")
    return h.with_columns(
        pl.col("ppr_points").ewm_mean(half_life=L0_HALF_LIFE, ignore_nulls=True, min_samples=1).over("player_id").alias("l0"),
        (pl.col("season") * 100 + pl.col("week")).alias("k"),
    ).select("player_id", "k", "l0").sort("k")


def attach_l0(rows: pl.DataFrame, hist: pl.DataFrame) -> pl.DataFrame:
    """As-of join on strictly earlier games (allow_exact_matches=False) so the target game never feeds its own feature."""
    r = rows.with_columns((pl.col("season") * 100 + pl.col("week")).alias("k")).sort("k")
    out = r.join_asof(hist, on="k", by="player_id", strategy="backward", allow_exact_matches=False)
    return out.drop("k")


def season_table(season: int, n_sims: int = 1000, seed: int = 11) -> pl.DataFrame:
    meta, _ = simulate_season([season], n_sims, seed=seed, train_end=season - 1, allow_test=True)
    S = meta.samples
    with np.errstate(all="ignore"):
        q = np.nanquantile(S, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        sd = np.nanstd(S, axis=0)
    n_act = meta.active.sum(0)
    unc = meta.raw.astype(np.float64).mean(0)  # zeros when inactive: the UNCONDITIONAL expected points
    rows = meta.with_columns(
        pl.Series("sim_sd", sd), pl.Series("sim_q05", q[0]), pl.Series("sim_q25", q[1]), pl.Series("sim_q50", q[2]),
        pl.Series("sim_q75", q[3]), pl.Series("sim_q95", q[4]), pl.Series("sim_uncond", unc),
        pl.Series("p_active_sim", n_act / S.shape[0]),
    ).with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
    ctx = team_games().filter(pl.col("season") == season).select(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "team", "gameday", "implied_pts", pl.col("team_spread"))
    rows = rows.join(ctx, on=["season", "week", "team"], how="left")
    rows = attach_l0(rows, l0_history())
    rows = attach_ecr(rows).drop("scrape_date").rename({"ecr_rank": "ecr_rank"})
    vegas = fit_vegas(build_dataset().filter(pl.col("season").is_in(list(TRAIN))).join(
        team_games().select("season", "week", "team", pl.col("implied_pts").alias("_ip")), on=["season", "week", "team"], how="left"
    ).with_columns(pl.col("implied_pts").fill_null(pl.col("_ip"))))
    rows = rows.with_columns(predict_vegas(rows, vegas))
    played = played_table()
    actual = build_dataset().filter(pl.col("season") == season).select(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "team", "player_id", "ppr_points")
    rows = (rows.join(played, on=["season", "week", "team", "player_id"], how="left")
            .join(actual, on=["season", "week", "team", "player_id"], how="left")
            .with_columns(pl.col("played").fill_null(False))
            .with_columns(pl.when(pl.col("played")).then(pl.col("ppr_points").fill_null(0.0)).otherwise(0.0).alias("ppr_actual")))
    return rows.drop("opp_right", strict=False)


def build_walkforward(seasons: list[int] | None = None, n_sims: int = 1000, force: bool = False) -> dict:
    seasons = seasons or SEASONS
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    timing = {}
    for s in seasons:
        path = OUT_DIR / f"season={s}.parquet"
        if path.exists() and not force:
            continue
        t0 = time.time()
        season_table(s, n_sims).write_parquet(path)
        timing[s] = round(time.time() - t0)
    # the final table always covers every season that has been built, not only the ones rebuilt in this call
    df = pl.concat([pl.read_parquet(OUT_DIR / f"season={s}.parquet") for s in SEASONS if (OUT_DIR / f"season={s}.parquet").exists()], how="diagonal_relaxed")
    # walk-forward calibrated consensus: curve for season s fit ONLY on ECR-era rows of earlier seasons
    parts = []
    for s in sorted(df["season"].unique().to_list()):
        prior = df.filter((pl.col("season") < s) & pl.col("played") & pl.col("ecr_rank").is_not_null()).with_columns(
            pl.col("ppr_actual").alias("ppr_points"))
        part = df.filter(pl.col("season") == s)
        if prior.height >= 2000:
            curves = fit_ecr_curve(prior)
            part = part.with_columns(predict_ecr(part, curves).alias("ecr_wf"))
        else:
            part = part.with_columns(pl.lit(None, dtype=pl.Float64).alias("ecr_wf"))
        parts.append(part)
    df = pl.concat(parts, how="diagonal_relaxed").sort("season", "week", "team", "player_id")
    FINAL.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(FINAL)
    manifest = {**stamp(), "built_at": datetime.now().isoformat(), "seasons": seasons, "n_sims": n_sims, "rows": df.height,
                "seconds_per_season": timing, "protocol": "annual refit: simulator fit through season-1; ECR curve fit on earlier seasons only"}
    (FINAL.parent / "ev_walkforward.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
