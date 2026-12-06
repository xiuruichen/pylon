"""Poll the public injury sources and archive every change with the time it was seen.

Layout under <data_dir>/wire/ (outside git: the raw payloads are large):
  polls.jsonl                       one line per fetch: time (UTC), source, content hash, changed?, error?
  raw/<source>/<hash16>.gz          the raw payload, kept only when the facts changed
  snap/<source>_<UTC>_<hash16>.json the normalized rows at that moment (the input to the change feed)
The 'time seen' is the earliest moment this poller saw a state, not the moment the team or league published it: polling every
15 minutes bounds the error to 15 minutes, and ESPN's own entry timestamps are kept separately in the rows.
"""
import gzip
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from nflml.config import settings
from nflml.wire import sources as S

MIN_INTERVAL = {"nfl": 300, "espn": 300, "sleeper": 20 * 3600}   # seconds between fetches of a source
SOURCES = {
    "nfl": (S.NFL_URL, lambda b: S.parse_nfl(b.decode("utf-8", "replace")), "html"),
    "espn": (S.ESPN_URL, S.parse_espn, "json"),
    "sleeper": (S.SLEEPER_URL, S.parse_sleeper, "json"),
}


def wire_dir() -> Path:
    d = settings.data_dir / "wire"
    for sub in ("raw", "snap", "raw_fail"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    return d


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _stamp(t: datetime) -> str:
    return t.strftime("%Y%m%dT%H%M%SZ")


def read_polls(d: Path | None = None) -> list[dict]:
    p = (d or wire_dir()) / "polls.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def _last(polls: list[dict], source: str, key: str):
    for r in reversed(polls):
        if r["source"] == source and r.get(key) is not None and not r.get("error"):
            return r
    return None


def poll_source(source: str, fetch=S.fetch_bytes, now: datetime | None = None, force: bool = False) -> dict:
    """Fetch one source, archive it if its facts changed, and log the poll. Never raises: a failure is logged and returned."""
    d = wire_dir()
    t = now or _now()
    polls = read_polls(d)
    last = _last(polls, source, "hash")
    recent = next((r for r in reversed(polls) if r["source"] == source), None)   # any attempt, failed or not, counts toward the interval
    if not force and recent and (t - datetime.fromisoformat(recent["fetched_at"])).total_seconds() < MIN_INTERVAL[source]:
        return {"source": source, "skipped": "polled too recently"}
    url, parse, ext = SOURCES[source]
    rec = {"fetched_at": t.isoformat(timespec="seconds"), "source": source, "hash": None, "changed": False, "rows": None, "error": None}
    raw = b""
    try:
        raw = fetch(url)
        parsed = parse(raw)
        rows = S.sanitize(parsed["rows"])
        rec["rows"], rec["hash"] = len(rows), S.content_hash(rows)
        rec["season"], rec["week"] = parsed.get("season"), parsed.get("week")
        if not last or last["hash"] != rec["hash"]:
            rec["changed"] = True
            h16 = rec["hash"][:16]
            (d / "raw" / source).mkdir(parents=True, exist_ok=True)
            (d / "raw" / source / f"{h16}.gz").write_bytes(gzip.compress(raw))
            (d / "snap" / f"{source}_{_stamp(t)}_{h16}.json").write_text(
                json.dumps({"source": source, "fetched_at": rec["fetched_at"], "season": rec["season"], "week": rec["week"], "hash": rec["hash"], "rows": rows},
                           separators=(",", ":")), encoding="utf-8")
    except Exception as e:   # network or layout failure: keep what was fetched for debugging, log, move on
        rec["error"] = f"{type(e).__name__}: {e}"[:300]
        if raw:
            (d / "raw_fail" / f"{source}_{_stamp(t)}.{ext}.gz").write_bytes(gzip.compress(raw))
    with (d / "polls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def poll_once(sources=("nfl", "espn", "sleeper"), force: bool = False) -> list[dict]:
    return [poll_source(s, force=force) for s in sources]


def watch(interval: int = 900, sources=("nfl", "espn", "sleeper"), max_polls: int | None = None, log=print) -> None:
    """Poll forever (Ctrl-C to stop). After a failure the wait doubles, up to an hour, so a down source is not hammered."""
    interval = max(300, interval)
    wait, n = interval, 0
    while max_polls is None or n < max_polls:
        res = poll_once(sources)
        n += 1
        bad = any(r.get("error") for r in res)
        wait = min(3600, wait * 2) if bad else interval
        log(" | ".join(f"{r['source']}: " + (r.get("skipped") or r.get("error") or f"{r['rows']} rows" + (" CHANGED" if r["changed"] else "")) for r in res) + f"  (next in {wait}s)")
        if max_polls is not None and n >= max_polls:
            break
        time.sleep(wait)
