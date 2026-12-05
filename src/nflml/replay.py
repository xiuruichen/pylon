"""Replay (mock-live): run the PRODUCTION forecast path on past weeks as if they were still in the future.

For each (season, week) we hide every result from that week onward, train on rows strictly before it, run `forecast_core` (the exact code
used for a live forecast), stamp it as generated the day before the first kickoff, archive it with a SHA-256, then score it against what really
happened with the same rules as the live record. This proves the live pipeline end to end on many real weeks and yields a long mock record.
Exploratory: the replayed seasons were seen during development.
"""
import contextlib
import hashlib
import json
from datetime import datetime, timedelta, timezone

import polars as pl

from nflml import forecast as fc
from nflml.backtest import dataset as ds, player_dataset as pd_, rosters as ros, team_dataset as td
from nflml.backtest.live_score import score_forecast
from nflml.backtest.walkforward import FINAL
from nflml.config import ROOT
from nflml.eval.metrics import paired_bootstrap_mae
from nflml.models import active as active_mod
from nflml.tracking.provenance import stamp

REPLAY_DIR = ROOT / "forecasts" / "replay"
HIDE = ("player_stats", "team_stats", "ff_opportunity", "snap_counts")


@contextlib.contextmanager
def hidden_from(season: int, week: int):
    """Hide results at or after (season, week): stat tables lose those rows and schedule scores become null."""
    real = ds._raw
    after = lambda: (pl.col("season").cast(pl.Int32) > season) | ((pl.col("season").cast(pl.Int32) == season) & (pl.col("week").cast(pl.Int32) >= week))

    def hidden(name):
        d = real(name)
        if name in HIDE:
            return d.filter(~after())
        if name == "schedules":
            return d.with_columns(pl.when(after()).then(None).otherwise(pl.col(c)).alias(c) for c in ("home_score", "away_score"))
        return d

    mods = (ds, pd_, ros, td, fc, active_mod)
    saved = {m: m._raw for m in mods}
    for m in mods:
        m._raw = hidden
    try:
        yield
    finally:
        for m, f in saved.items():
            m._raw = f


def _before(df: pl.DataFrame, season: int, week: int) -> pl.DataFrame:
    return df.filter((pl.col("season") < season) | ((pl.col("season") == season) & (pl.col("week") < week)))


def replay_week(season: int, week: int, n_sims: int, table: pl.DataFrame, resid: pl.DataFrame, out_dir=REPLAY_DIR) -> tuple[dict, pl.DataFrame | None]:
    sched = ds._raw("schedules").filter((pl.col("season") == season) & (pl.col("week") == week) & (pl.col("game_type") == "REG"))
    # stamped as issued the evening before the main (Sunday) slate: after the Friday consensus scrape and the injury reports it uses,
    # so a Thursday game is excluded from scoring, exactly as in the live Friday procedure
    modal_day = sched["gameday"].mode().sort()[0]
    generated = (datetime.strptime(modal_day, "%Y-%m-%d") - timedelta(days=1)).replace(hour=23, tzinfo=timezone.utc)
    with hidden_from(season, week):
        f = fc.forecast_core(season, week, n_sims, _before(table, season, week), _before(resid, season, week), fc.MODEL_VERSION)
    f.update({"generated_at": generated.isoformat(), "replay": True})
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"forecast_{season}_w{week:02d}_{fc.MODEL_VERSION}_replay.json"
    path.write_text(json.dumps(f, default=float), encoding="utf-8")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with open(out_dir / "SHA256SUMS", "a", encoding="utf-8", newline="\n") as fh:
        fh.write(f"{digest} *{path.name}\n")
    summary, rows = score_forecast(f, season, week, fc.MODEL_VERSION)
    summary["sha256"] = digest
    return summary, rows


def run_replay(season: int, weeks: list[int], n_sims: int = 500, demo_week: int | None = None) -> dict:
    table = pl.read_parquet(FINAL)
    resid = pl.read_parquet(fc.RESIDUALS)
    per_week, pooled = [], []
    for w in weeks:
        s, rows = replay_week(season, w, n_sims, table, resid)
        per_week.append(s)
        if rows is not None:
            pooled.append(rows)
        if demo_week == w:
            src = REPLAY_DIR / f"forecast_{season}_w{w:02d}_{fc.MODEL_VERSION}_replay.json"
            dst = ROOT / "dashboard" / "data" / src.name
            dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    d = pl.concat(pooled, how="diagonal_relaxed")
    cond = d.filter(pl.col("played") & pl.col("ecr_cond").is_not_null())
    y = cond["ppr_points"].to_numpy()
    mae = lambda c: float(abs(cond[c].to_numpy() - y).mean())
    unc = d.filter(pl.col("ecr_cond").is_not_null())
    yu = unc["ppr_points"].to_numpy()
    out = {**stamp(), "exploratory": True, "season": season, "weeks": weeks, "n_sims": n_sims, "weeks_scored": len(pooled),
           "conditional_rows": cond.height,
           "conditional_mae": {c: mae(c) for c in ("stack_cond", "ecr_cond", "sim_cond")},
           "mae_diff_ci95": {"stack_minus_consensus": list(paired_bootstrap_mae(cond, "stack_cond", "ecr_cond")),
                             "stack_minus_simulator": list(paired_bootstrap_mae(cond, "stack_cond", "sim_cond"))},
           "coverage_90": float(((cond["ppr_points"] >= cond["lo90"]) & (cond["ppr_points"] <= cond["hi90"])).mean()),
           "unconditional_mae": {"stack_x_p_active": float(abs(unc["stack_unc"].to_numpy() - yu).mean()),
                                 "consensus_x_appearance_rate": float(abs(unc["ecr_unc"].to_numpy() - yu).mean())},
           "per_week": per_week}
    (REPLAY_DIR / f"replay_summary_{season}_w{min(weeks)}-{max(weeks)}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
