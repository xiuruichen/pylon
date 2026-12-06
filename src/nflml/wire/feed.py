"""Turn archived snapshots into a change feed: who was listed, upgraded, downgraded or cleared, and when this poller first saw it.

Pure functions over normalized snapshots (see capture.py), so the same archive always gives the same feed.
Players are joined to nflverse ids by id where a source gives one and by (team, exact normalized name) otherwise.
A name that matches no one, or more than one player, stays unmatched and is counted: there is no fuzzy matching.
"""
import json
import re
from collections import defaultdict

STATUS_RANK = {"none": 0, "probable": 1, "questionable": 2, "doubtful": 3, "out": 4, "inactive": 4, "ir": 5, "pup": 5, "nfi": 5, "suspended": 5, "covid": 5, "na": 5}
PRACTICE_RANK = {"none": 0, "full": 0, "limited": 1, "dnp": 2}
SUFFIX = re.compile(r"\b(jr|sr|ii|iii|iv|v)\b\.?")


def name_key(name: str) -> str:
    s = SUFFIX.sub("", (name or "").lower().replace(".", "").replace("'", "").replace("-", " "))
    return " ".join(re.sub(r"[^a-z ]", "", s).split())


class Resolver:
    """(team, name) and espn id -> gsis id, built from nflverse's id table plus the current season's injury rows."""

    def __init__(self, ids_rows: list[dict], extra: list[dict] = ()):
        self.by_espn: dict[str, str] = {}
        by_tn: dict[tuple, set] = defaultdict(set)
        by_n: dict[str, set] = defaultdict(set)
        for r in list(ids_rows) + list(extra):
            g = r.get("gsis_id")
            if not g:
                continue
            if r.get("espn_id"):
                self.by_espn[str(r["espn_id"]).split(".")[0]] = g
            k = name_key(r.get("name") or r.get("full_name") or "")
            if k:
                by_tn[(r.get("team"), k)].add(g)
                by_n[k].add(g)
        self.by_tn, self.by_n = by_tn, by_n

    def resolve(self, row: dict) -> str | None:
        if row.get("gsis_id"):
            return row["gsis_id"]
        if row.get("espn_id") and str(row["espn_id"]) in self.by_espn:
            return self.by_espn[str(row["espn_id"])]
        k = name_key(row["name"])
        c = self.by_tn.get((row["team"], k), set())
        return next(iter(c)) if len(c) == 1 else None   # a name-only match is deliberately not allowed (traded players are ambiguous)


def _key(r: dict) -> tuple:
    return (r["team"], name_key(r["name"]))


def _describe(r: dict | None) -> dict:
    return {"status": (r or {}).get("status", "none"), "practice": (r or {}).get("practice", "none"), "body": (r or {}).get("body", "")}


def diff_snapshots(prev: dict, cur: dict, resolver: Resolver | None = None) -> list[dict]:
    """Events between two snapshots of the same source. A week change (nfl) starts a new report: no events, the new week is its own baseline."""
    if cur["source"] == "nfl" and (prev.get("week"), prev.get("season")) != (cur.get("week"), cur.get("season")):
        return []
    a = {_key(r): r for r in prev["rows"]}
    b = {_key(r): r for r in cur["rows"]}
    ev = []
    for k in sorted(set(a) | set(b)):
        old, new = a.get(k), b.get(k)
        row = new or old
        o, n = _describe(old), _describe(new)
        base = {"t": cur["fetched_at"], "source": cur["source"], "season": cur.get("season"), "week": cur.get("week"), "team": row["team"], "name": row["name"],
                "pos": row.get("pos", ""), "gsis": resolver.resolve(row) if resolver else None, "body": n["body"] or o["body"]}
        if o["status"] != n["status"]:
            d = STATUS_RANK.get(n["status"], 0) - STATUS_RANK.get(o["status"], 0)
            kind = "listed" if old is None else "cleared" if new is None else "downgrade" if d > 0 else "upgrade" if d < 0 else "status"
            ev.append({**base, "kind": kind, "field": "game status", "old": o["status"], "new": n["status"], "step": d})
        if o["practice"] != n["practice"] and cur["source"] == "nfl" and old is not None and new is not None:   # a row appearing or vanishing is not a practice change
            d = PRACTICE_RANK.get(n["practice"], 0) - PRACTICE_RANK.get(o["practice"], 0)
            ev.append({**base, "kind": "practice", "field": "practice", "old": o["practice"], "new": n["practice"], "step": d})
        if old and new and o["body"] != n["body"] and o["status"] == n["status"] and o["practice"] == n["practice"]:
            ev.append({**base, "kind": "body", "field": "injury", "old": o["body"], "new": n["body"], "step": 0})
    return ev


def build_events(snaps: list[dict], resolver: Resolver | None = None) -> list[dict]:
    """All events across the archive, oldest first. The first snapshot of each source is a baseline, not an event."""
    by_src: dict[str, list[dict]] = defaultdict(list)
    for s in sorted(snaps, key=lambda s: s["fetched_at"]):
        by_src[s["source"]].append(s)
    ev = []
    for lst in by_src.values():
        for p, c in zip(lst, lst[1:]):
            ev.extend(diff_snapshots(p, c, resolver))
    ev.sort(key=lambda e: (e["t"], e["team"], e["name"]))
    for i, e in enumerate(ev):
        e["id"] = i
    return ev


def board(snaps: list[dict], resolver: Resolver | None = None) -> list[dict]:
    """Current state of every listed player: the newest snapshot of each source, merged by player."""
    latest: dict[str, dict] = {}
    for s in sorted(snaps, key=lambda s: s["fetched_at"]):
        latest[s["source"]] = s
    out: dict[tuple, dict] = {}
    for src in ("sleeper", "espn", "nfl"):   # the official report last, so its practice and status win
        s = latest.get(src)
        if not s:
            continue
        for r in s["rows"]:
            if src != "nfl" and r["status"] == "none":   # ESPN lists healthy players too; only the official report's rows count when nothing is wrong
                continue
            e = out.setdefault(_key(r), {"team": r["team"], "name": r["name"], "pos": r.get("pos", ""), "gsis": resolver.resolve(r) if resolver else None, "src": {}})
            e["src"][src] = {"status": r["status"], "practice": r["practice"], "body": r.get("body", ""), "ts": r.get("ts"), "return": r.get("return")}
            if r.get("pos"):
                e["pos"] = r["pos"]
            e["gsis"] = e["gsis"] or (resolver.resolve(r) if resolver else None)
    rows = list(out.values())
    for e in rows:
        off = e["src"].get("nfl")
        e["status"] = max((s["status"] for s in e["src"].values()), key=lambda x: STATUS_RANK.get(x, 0))   # the most serious designation any source shows (an official practice-only row must not hide ESPN's)
        e["practice"] = off["practice"] if off else "none"
        e["official"] = off is not None
    return sorted(rows, key=lambda e: (-STATUS_RANK.get(e["status"], 0), e["team"], e["name"]))


def timelines(snaps: list[dict]) -> dict:
    """Per player and week: the sequence of official-report states this poller saw, e.g. limited -> limited -> full."""
    out: dict[str, list] = defaultdict(list)
    for s in sorted((s for s in snaps if s["source"] == "nfl"), key=lambda s: s["fetched_at"]):
        for r in s["rows"]:
            k = f"{r['team']}|{name_key(r['name'])}|{s.get('season')}|{s.get('week')}"
            seq = out[k]
            st = (r["practice"], r["status"])
            if not seq or seq[-1][1:] != list(st):
                seq.append([s["fetched_at"], r["practice"], r["status"]])
    return {k: v for k, v in out.items()}


def summary(polls: list[dict], events: list[dict], bd: list[dict]) -> dict:
    ok = [p for p in polls if not p.get("error")]
    src = {}
    for s in ("nfl", "espn", "sleeper"):
        mine = [p for p in polls if p["source"] == s]
        good = [p for p in mine if not p.get("error")]
        src[s] = {"polls": len(mine), "errors": len(mine) - len(good), "changes": sum(1 for p in good if p.get("changed")),
                  "last": good[-1]["fetched_at"] if good else None, "rows": good[-1]["rows"] if good else None}
    listed = [e for e in bd if e["src"].get("nfl") or e["src"].get("espn")]
    return {"first_poll": polls[0]["fetched_at"] if polls else None, "last_poll": ok[-1]["fetched_at"] if ok else None, "polls": len(polls), "sources": src,
            "events": len(events), "board_players": len(bd), "board_unmatched": sum(1 for e in bd if not e["gsis"]), "listed_unmatched": sum(1 for e in listed if not e["gsis"])}


def load_snaps(d) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((d / "snap").glob("*.json"))]
