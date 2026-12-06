"""stacker-v2-wire: the archived stacker-v2 forecast with P(active) updated from the latest official injury report. Prospective only.

What it does and why it is this narrow
- The simulator, the stack and the bands are NOT re-run: they come unchanged from the archived stacker-v2 forecast.
- P(active) is replaced only for players the official report designates (questionable, doubtful, out), and only from a report that carries
  game-status designations (a Wednesday/Thursday practice-only report is outside what P(active) was trained on, so it changes nothing).
  The new value is the empirical share of players with that designation, practice level and position who played, 2020-2024: a lookup in
  the same distribution the original model learned, not a new model.
- A player whose game has already kicked off is left as it was and is excluded from scoring.
- Every update is a new immutable file in forecasts/wire/ (never forecasts/live/) with its own SHA256SUMS. Evaluation is prospective only:
  there is no timestamped history before capture began, so nothing here can be backtested.
"""
import hashlib
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import polars as pl

from nflml.config import ROOT
from nflml.wire import capture, feed

ARCHIVE = ROOT / "forecasts" / "wire"
MODEL = "stacker-v2-wire"
HIST = (2020, 2024)            # seasons whose final reports define the lookup (every one has report timestamps)
RC = {"questionable": 2, "doubtful": 3, "out": 4, "inactive": 4}
PC = {"full": 1, "limited": 2, "dnp": 3, "none": 0}
K = 10.0                       # shrinkage toward the designation-level rate
MIN_STATUS_ROWS = 10           # a report with fewer game designations is practice-only


def history() -> pl.DataFrame:
    from nflml.backtest.walkforward import FINAL
    from nflml.models.active import injury_table

    t = pl.read_parquet(FINAL).filter(pl.col("season").is_between(*HIST) & pl.col("played").is_not_null()).select(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), "player_id", "position", pl.col("played").cast(pl.Int32))
    return t.join(injury_table(), on=["season", "week", "player_id"], how="inner").filter(pl.col("report_code") > 0)


def rate_table(h: pl.DataFrame | None = None) -> dict:
    h = history() if h is None else h
    lvl = {r["report_code"]: (r["w"], r["n"]) for r in h.group_by("report_code").agg(pl.col("played").sum().alias("w"), pl.len().alias("n")).iter_rows(named=True)}
    cell = {(r["report_code"], r["practice_code"], r["position"]): (r["w"], r["n"])
            for r in h.group_by("report_code", "practice_code", "position").agg(pl.col("played").sum().alias("w"), pl.len().alias("n")).iter_rows(named=True)}
    return {"level": lvl, "cell": cell}


def lookup(tab: dict, rc: int, pc: int, pos: str) -> tuple[float, int]:
    w0, n0 = tab["level"].get(rc, (0, 0))
    parent = (w0 / n0) if n0 else 0.5
    w, n = tab["cell"].get((rc, pc, pos), (0, 0))
    return float((w + K * parent) / (n + K)), int(n)


def kickoffs(season: int, week: int) -> dict:
    """team -> kickoff (UTC) from the schedule (listed in Eastern time)."""
    from nflml.backtest.dataset import _norm, _raw

    s = _raw("schedules").filter((pl.col("season") == season) & (pl.col("week") == week) & (pl.col("game_type") == "REG")).with_columns(_norm("home_team"), _norm("away_team"))
    et = ZoneInfo("America/New_York")
    out = {}
    for r in s.iter_rows(named=True):
        if not r["gametime"]:   # kickoff not set yet: the team stays out of the map, so its players are treated as locked (never changed)
            continue
        ko =datetime.fromisoformat(f"{r['gameday']}T{r['gametime']}").replace(tzinfo=et).astimezone(timezone.utc)
        out[r["home_team"]] = out[r["away_team"]] = ko
    return out


def latest_official(snaps: list[dict], season: int, week: int) -> dict | None:
    c = [s for s in snaps if s["source"] == "nfl" and s.get("season") == season and s.get("week") == week]
    return c[-1] if c else None


def make_update(forecast: dict, snaps: list[dict], tab: dict, ko: dict, now: datetime, resolver: feed.Resolver) -> dict | None:
    """-> the wire forecast dict, or None when there is nothing to update (no game-status report yet, or no change)."""
    season, week = forecast["season"], forecast["week"]
    nfl = latest_official(snaps, season, week)
    if nfl is None:
        return None
    n_status = sum(1 for r in nfl["rows"] if r["status"] != "none")
    if n_status < MIN_STATUS_ROWS:
        return None
    by_gsis = {}
    for r in nfl["rows"]:
        g = resolver.resolve(r)
        if g:
            by_gsis[g] = r
    gen = datetime.fromisoformat(forecast["generated_at"])
    espn = next((s for s in reversed(snaps) if s["source"] == "espn"), None)
    espn_out = {}
    if espn:
        for r in espn["rows"]:
            if r["status"] in ("out", "inactive") and r.get("ts") and datetime.fromisoformat(r["ts"].replace("Z", "+00:00")) > gen:
                g = resolver.resolve(r)
                if g:
                    espn_out[g] = r
    players, changed = [], 0
    for p in forecast["players"]:
        q = dict(p)
        k = ko.get(p["team"])
        q["p_active_forecast"] = p["p_active"]
        if k is None or k <= now:
            q["wire"] = {"locked": True}
        else:
            r = by_gsis.get(p["id"])
            rc = pc = None
            if r and r["status"] in RC:
                rc, pc, why = RC[r["status"]], PC[r["practice"]], f"official report: {r['status']}"
            elif r is None and p["id"] in espn_out:   # ESPN only fills in for players the official page does not list
                rc, pc, why = 4, 0, "ESPN lists out (newer than the forecast)"
            if rc:
                v, n = lookup(tab, rc, pc, p["pos"])
                q["p_active"], q["expected"] = v, p["stack"] * v
                q["wire"] = {"reason": why, "rc": rc, "pc": pc, "lookup_n": n}
                changed += abs(v - p["p_active"]) > 1e-9
            else:
                q["wire"] = {"unchanged": True}
        players.append(q)
    if not changed:
        return None
    return {**{k: v for k, v in forecast.items() if k not in ("players",)}, "model_version": MODEL, "based_on": {"model": forecast["model_version"], "generated_at": forecast["generated_at"]},
            "generated_at": now.isoformat(timespec="seconds"), "wire": {"official_snapshot": nfl["fetched_at"], "official_hash": nfl["hash"], "status_rows": n_status, "lookup_seasons": list(HIST), "players_changed": int(changed)},
            "players": players}


def run(season: int, week: int, now: datetime | None = None) -> dict:
    from nflml.wire.view import make_resolver

    now = now or datetime.now(timezone.utc)
    d = capture.wire_dir()
    base = json.loads((ROOT / "forecasts" / "live" / f"forecast_{season}_w{week:02d}_stacker-v2.json").read_text(encoding="utf-8"))
    out = make_update(base, feed.load_snaps(d), rate_table(), kickoffs(season, week), now, make_resolver())
    if out is None:
        return {"written": False, "reason": "no game-status report yet, or nothing would change"}
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    sig = hashlib.sha256(json.dumps([(p["id"], round(p["p_active"], 6)) for p in out["players"]]).encode()).hexdigest()
    files = sorted(ARCHIVE.glob(f"forecast_{season}_w{week:02d}_{MODEL}_*.json"))
    if files:   # only the NEWEST file counts: a report that reverts to an older state must still produce a new newest file
        prev = json.loads(files[-1].read_text(encoding="utf-8"))
        if hashlib.sha256(json.dumps([(p["id"], round(p["p_active"], 6)) for p in prev["players"]]).encode()).hexdigest() == sig:
            return {"written": False, "reason": f"same probabilities as {files[-1].name}"}
    name = f"forecast_{season}_w{week:02d}_{MODEL}_{now.strftime('%Y%m%dT%H%M%SZ')}.json"
    body = json.dumps(out, default=float)
    (ARCHIVE / name).write_text(body, encoding="utf-8")
    with open(ARCHIVE / "SHA256SUMS", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{hashlib.sha256(body.encode()).hexdigest()} *{name}\n")
    return {"written": True, "file": name, **out["wire"]}


def score(season: int, week: int) -> list[dict]:
    """Prospective score of every wire update of a week: p_active before vs after, on unlocked players whose game has finished."""
    from nflml.backtest.dataset import _norm, _raw
    from nflml.backtest.walkforward import played_table

    sched = _raw("schedules").filter((pl.col("season") == season) & (pl.col("week") == week) & (pl.col("game_type") == "REG")).with_columns(_norm("home_team"), _norm("away_team"))
    done = set(sched.filter(pl.col("home_score").is_not_null())["home_team"].to_list()) | set(sched.filter(pl.col("home_score").is_not_null())["away_team"].to_list())
    played = {(r["team"], r["player_id"]): bool(r["played"]) for r in played_table().filter((pl.col("season") == season) & (pl.col("week") == week)).iter_rows(named=True)}
    res = []
    for f in sorted(ARCHIVE.glob(f"forecast_{season}_w{week:02d}_{MODEL}_*.json")):
        w = json.loads(f.read_text(encoding="utf-8"))
        rows = [p for p in w["players"] if not p["wire"].get("locked") and p["team"] in done]
        if not rows:
            res.append({"file": f.name, "status": "no finished, unlocked games yet"})
            continue
        y = np.array([played.get((p["team"], p["id"]), False) for p in rows], float)
        o = np.clip([p["p_active_forecast"] for p in rows], 1e-3, 1 - 1e-3)
        n = np.clip([p["p_active"] for p in rows], 1e-3, 1 - 1e-3)
        ch = np.abs(o - n) > 1e-9

        def m(p, y, mask):
            p, y = p[mask], y[mask]
            return {"n": int(mask.sum()), "brier": float(np.mean((p - y) ** 2)), "logloss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))} if mask.any() else None
        res.append({"file": f.name, "generated_at": w["generated_at"], "scored_players": len(rows), "changed_players": int(ch.sum()),
                    "before_changed": m(o, y, ch), "after_changed": m(n, y, ch), "before_all": m(o, y, np.ones(len(rows), bool)), "after_all": m(n, y, np.ones(len(rows), bool))})
    (ARCHIVE / "scores").mkdir(exist_ok=True)
    (ARCHIVE / "scores" / f"score_{season}_w{week:02d}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res
