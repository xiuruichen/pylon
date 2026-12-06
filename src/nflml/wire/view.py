"""Build dashboard/data/wire.json from the capture archive (events, current board, per-player timelines, capture health)."""
import json

import polars as pl

from nflml.config import ROOT, settings
from nflml.wire import capture, feed
from nflml.wire.sources import norm_team

MAX_EVENTS = 800


def make_resolver() -> feed.Resolver:
    rows = []
    ids = settings.raw_dir / "ff_playerids.parquet"
    if ids.exists():
        d = pl.read_parquet(ids).filter(pl.col("gsis_id").is_not_null())
        rows += [{"gsis_id": r["gsis_id"], "espn_id": r["espn_id"], "name": r["name"], "team": norm_team(r["team"] or "")} for r in d.iter_rows(named=True)]
    inj = settings.raw_dir / "injuries.parquet"
    extra = []
    if inj.exists():
        d = pl.read_parquet(inj).filter(pl.col("gsis_id").is_not_null()).select("gsis_id", "full_name", "team").unique()
        extra = [{"gsis_id": r["gsis_id"], "name": r["full_name"], "team": norm_team(r["team"] or "")} for r in d.iter_rows(named=True)]
    return feed.Resolver(rows, extra)


def build() -> dict:
    d = capture.wire_dir()
    snaps, polls = feed.load_snaps(d), capture.read_polls(d)
    if not snaps:
        raise SystemExit("no snapshots yet: run `nflml wire-poll` first")
    res = make_resolver()
    ev = feed.build_events(snaps, res)
    bd = feed.board(snaps, res)
    season = max((s.get("season") or 0) for s in snaps)
    week = max((s.get("week") or 0) for s in snaps if s["source"] == "nfl")
    tl = feed.timelines(snaps)
    for e in bd:   # each board row carries the sequence of official-report states seen this week (practice, game status)
        e["tl"] = tl.get(f"{e['team']}|{feed.name_key(e['name'])}|{season}|{week}", [])
    out = {"summary": feed.summary(polls, ev, bd), "events": ev[-MAX_EVENTS:], "board": bd, "season": season, "week": week}
    p = ROOT / "dashboard" / "data" / "wire.json"
    p.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    return out["summary"]
