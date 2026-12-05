"""Live game-result forecasts (win probability, margin, total) with an immutable archive and a scoring path.

Run from the frozen tag (scripts/weekly_games.sh). Each model is fit on seasons before the forecast season (the annual-refit protocol of the
evaluation), predicts the next unplayed week, and the file is archived with a SHA-256 BEFORE kickoff. Only games that kicked off after the
archive was generated are scored (`score_games`), so late archives never count games that had already started.
"""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from nflml.backtest.games_eval import all_models, crps_normal, played
from nflml.backtest.team_games import game_table
from nflml.config import ROOT
from nflml.tracking.provenance import stamp

VERSION = "games-v1"
ARCHIVE = ROOT / "forecasts" / "games"
NEED = ["spread_line", "total_line", "home_moneyline", "away_moneyline"]
ET = ZoneInfo("America/New_York")


def filename(season: int, week: int, version: str = VERSION) -> str:
    return f"games_{season}_w{week:02d}_{version}.json"


def assert_not_archived(season: int, week: int, archive=ARCHIVE, version: str = VERSION) -> None:
    if (archive / filename(season, week, version)).exists():
        raise RuntimeError(f"Week {week} of {season} is already archived for {version}; the archive is immutable.")


def next_week(g: pl.DataFrame) -> tuple[int, int]:
    r = g.filter(pl.col("home_win").is_null() & pl.col("spread_line").is_not_null()).sort("season", "week").row(0, named=True)
    return int(r["season"]), int(r["week"])


def kickoff_utc(gameday, gametime: str | None) -> str:
    hh, mm = (gametime or "13:00").split(":")
    t = datetime(gameday.year, gameday.month, gameday.day, int(hh), int(mm), tzinfo=ET)
    return t.astimezone(timezone.utc).isoformat()


def forecast_games(season: int | None = None, week: int | None = None, out_dir=None, archive: bool = False, archive_dir=ARCHIVE) -> dict:
    g = game_table()
    season, week = (season, week) if season and week else next_week(g)
    assert_not_archived(season, week, archive_dir)
    target = g.filter((pl.col("season") == season) & (pl.col("week") == week) & pl.col("home_win").is_null())
    if target.height == 0:
        raise RuntimeError(f"no unplayed games for {season} week {week}")
    train = played(g).drop_nulls(NEED).filter(pl.col("season") < season)
    models = all_models(g)
    preds = {name: fn(train, target) for name, fn in models.items()}
    sched = {r["game_id"]: r for r in _gametimes()}
    games = []
    for i, r in enumerate(target.iter_rows(named=True)):
        gt = sched.get(r["game_id"], {})
        games.append({
            "game_id": r["game_id"], "home": r["home_team"], "away": r["away_team"], "gameday": str(r["gameday"]), "gametime_et": gt.get("gametime"),
            "kickoff_utc": kickoff_utc(r["gameday"], gt.get("gametime")), "spread_line": r["spread_line"], "total_line": r["total_line"],
            "home_moneyline": r["home_moneyline"], "away_moneyline": r["away_moneyline"],
            "models": {n: {k: float(p[k][i]) for k in ("p_home", "mu_margin", "sd_margin", "mu_total", "sd_total")} for n, p in preds.items()},
        })
    out = {**stamp(), "generated_at": datetime.now(timezone.utc).isoformat(), "season": season, "week": week, "model_version": VERSION, "train_through": season - 1,
           "n_train_games": train.height, "models": list(models), "games": games,
           "notes": ["Win probability, margin (home minus away) and total points; margin and total are normal with dispersion from out-of-fold training residuals.",
                     "'vegas' is the closing line (de-vigged moneyline probability, spread, total) and is the benchmark, not a model of ours.",
                     "Only games that kick off after generated_at are scored."]}
    d = out_dir or ROOT / "forecasts" / "games_scratch"
    d.mkdir(parents=True, exist_ok=True)
    path = d / filename(season, week)
    path.write_text(json.dumps(out, default=float, indent=1), encoding="utf-8")
    if archive:
        archive_dir.mkdir(parents=True, exist_ok=True)
        dest = archive_dir / path.name
        shutil.copyfile(path, dest)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        with open(archive_dir / "SHA256SUMS", "a", encoding="utf-8", newline="\n") as f:
            f.write(f"{digest} *{dest.name}\n")
        out["archive_sha256"] = digest
    return out


def _gametimes():
    from nflml.backtest.dataset import _raw

    return _raw("schedules").select("game_id", "gametime").to_dicts()


# ---------------------------------------------------------------- scoring
def score_games(season: int, week: int, archive_dir=ARCHIVE, version: str = VERSION) -> dict:
    """Score an archived forecast on games that kicked off after it was generated and have results."""
    f = json.loads((archive_dir / filename(season, week, version)).read_text(encoding="utf-8"))
    res = {r["game_id"]: r for r in _results()}
    gen = f["generated_at"]
    rows = []
    for gm in f["games"]:
        r = res.get(gm["game_id"])
        if r is None or r["home_score"] is None or gm["kickoff_utc"] <= gen:
            continue
        rows.append((gm, r["home_score"] - r["away_score"], r["home_score"] + r["away_score"]))
    scored = {}
    for name in f["models"]:
        ll, br, mc, tc = [], [], [], []
        for gm, margin, total in rows:
            m = gm["models"][name]
            y = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
            p = float(np.clip(m["p_home"], 1e-4, 1 - 1e-4))
            ll.append(-(y * np.log(p) + (1 - y) * np.log(1 - p)))
            br.append((p - y) ** 2)
            mc.append(float(crps_normal(np.array([margin], float), np.array([m["mu_margin"]]), np.array([m["sd_margin"]]))[0]))
            tc.append(float(crps_normal(np.array([total], float), np.array([m["mu_total"]]), np.array([m["sd_total"]]))[0]))
        scored[name] = {"logloss": ll, "brier": br, "margin_crps": mc, "total_crps": tc}
    out = {"season": season, "week": week, "model_version": version, "archive_generated_at": gen, "n_scored": len(rows), "game_ids": [g["game_id"] for g, _, _ in rows], "per_game": scored}
    d = archive_dir / "scores"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"scores_{season}_w{week:02d}_{version}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def _results():
    from nflml.backtest.dataset import _raw

    return _raw("schedules").select("game_id", "home_score", "away_score").to_dicts()


def games_status(archive_dir=ARCHIVE, version: str = VERSION, boot: int = 2000) -> dict:
    """Pooled prospective record: every scored week of this version, every model vs the Vegas benchmark (game-level paired bootstrap)."""
    files = sorted((archive_dir / "scores").glob(f"scores_*_{version}.json")) if (archive_dir / "scores").exists() else []
    pooled: dict[str, dict[str, list]] = {}
    n = 0
    for p in files:
        s = json.loads(p.read_text(encoding="utf-8"))
        n += s["n_scored"]
        for name, d in s["per_game"].items():
            for k, v in d.items():
                pooled.setdefault(name, {}).setdefault(k, []).extend(v)
    if not pooled or n == 0:
        return {"version": version, "weeks": len(files), "n_games": 0, "models": {}}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, n, size=(boot, n))
    out = {"version": version, "weeks": len(files), "n_games": n, "models": {}}
    for name, d in pooled.items():
        m = {k: float(np.mean(v)) for k, v in d.items()}
        diff = {}
        if name != "vegas" and "vegas" in pooled:
            for k in ("logloss", "margin_crps", "total_crps"):
                dd = np.array(d[k]) - np.array(pooled["vegas"][k])
                bs = dd[idx].mean(1)
                diff[k] = [float(dd.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        out["models"][name] = {"metrics": m, "vs_vegas": diff}
    return out
