"""Fetch and normalize public injury-report sources into one row format.

Sources
- nfl:  the official NFL injury report page (nfl.com/injuries): per player, practice participation and game status, as submitted by teams.
- espn: ESPN's public injuries JSON: per player, a status, body part and the time that entry was last updated.

Only facts are kept (status, practice level, body part, times). Commentary text from either source is not stored in the normalized rows.
"""
import gzip
import json
import re
import urllib.request
from html.parser import HTMLParser

NFL_URL = "https://www.nfl.com/injuries/"
ESPN_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"
USER_AGENT = "pylon-research/1.0 (personal forecasting project; polite polling)"

TEAM_ALIAS = {"AZ": "ARI", "LAR": "LA", "STL": "LA", "WSH": "WAS", "JAC": "JAX", "LVR": "LV", "OAK": "LV", "SD": "LAC", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "SL": "LA"}

# Game-status designations used by the official report and ESPN, mapped to one vocabulary. Anything else fails loudly (see norm_status).
GAME_STATUS = {"": "none", "Questionable": "questionable", "Doubtful": "doubtful", "Out": "out", "Injured Reserve": "ir", "Active": "none",
               "Inactive": "inactive", "Probable": "probable", "Physically Unable to Perform": "pup", "Non-Football Injury/Illness": "nfi",
               "Suspended": "suspended", "Reserve/COVID-19": "covid", "Day-To-Day": "questionable",
               "IR": "ir", "PUP": "pup", "Sus": "suspended", "COV": "covid", "NA": "na"}   # the last five are Sleeper's spellings
PRACTICE = {"": "none", "Did Not Participate In Practice": "dnp", "Limited Participation in Practice": "limited", "Full Participation in Practice": "full"}


def norm_team(t: str) -> str:
    t = (t or "").strip().upper()
    return TEAM_ALIAS.get(t, t)


def norm_status(s: str) -> str:
    s = (s or "").strip()
    if s not in GAME_STATUS:
        raise ValueError(f"unknown game status {s!r}: add it to GAME_STATUS (a new designation must not be guessed)")
    return GAME_STATUS[s]


def norm_practice(s: str) -> str:
    s = (s or "").strip()
    if s not in PRACTICE:
        raise ValueError(f"unknown practice status {s!r}: add it to PRACTICE")
    return PRACTICE[s]


def fetch_bytes(url: str, timeout: int = 40) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            data = gzip.decompress(data)
    return data


class _NflParser(HTMLParser):
    """The report page is server-rendered: a matchup strip per game (team abbreviations and nicknames), then one table per team."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.nick_abbr: dict[str, str] = {}
        self.tables: list[tuple[str, list[list[str]], list[str]]] = []   # (team nickname, rows, row slugs)
        self._cap = None      # ("abbr"|"nick"|"title"|"cell", buffer)
        self._abbr = None
        self._title = None
        self._rows = None
        self._slugs = None
        self._cells = None
        self._slug = None
        self._in_table = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class", "") or ""
        if tag == "span" and "nfl-c-matchup-strip__team-abbreviation" in cls:
            self._cap = ("abbr", [])
        elif tag == "a" and "nfl-c-matchup-strip__team-fullname" in cls:
            self._cap = ("nick", [])
        elif tag == "div" and "d3-o-section-sub-title" in cls:
            self._cap = ("title_wait", [])
        elif tag == "span" and self._cap and self._cap[0] == "title_wait":
            self._cap = ("title", [])
        elif tag == "table" and "d3-o-reports--detailed" in cls:
            self._in_table, self._rows, self._slugs = True, [], []
        elif self._in_table and tag == "tr":
            self._cells, self._slug = [], None
        elif self._in_table and tag == "td":
            self._cap = ("cell", [])
        elif self._in_table and tag == "a" and a.get("href", "").startswith("/players/"):
            self._slug = a["href"].strip("/").split("/")[-1]

    def handle_endtag(self, tag):
        if self._cap and tag in ("span", "a", "td"):
            kind, buf = self._cap
            text = " ".join("".join(buf).split())
            if kind == "abbr" and tag == "span":
                self._abbr, self._cap = text, None
            elif kind == "nick" and tag == "a":
                if self._abbr:
                    self.nick_abbr[text] = self._abbr
                self._cap = None
            elif kind == "title" and tag == "span":
                self._title, self._cap = text, None
            elif kind == "cell" and tag == "td":
                self._cells.append(text)
                self._cap = None
        elif tag == "tr" and self._in_table and self._cells:
            if self._cells[0] and len(self._cells) >= 5:
                self._rows.append(self._cells)
                self._slugs.append(self._slug)
            self._cells = None
        elif tag == "table" and self._in_table:
            self.tables.append((self._title or "", self._rows, self._slugs))
            if not self._title:
                raise ValueError("nfl.com injury page: a report table has no team title (page layout changed?)")
            self._in_table, self._title = False, None   # each table must bring its own title

    def handle_data(self, data):
        if self._cap and self._cap[0] in ("abbr", "nick", "title", "cell"):
            self._cap[1].append(data)


def parse_nfl(html: str) -> dict:
    """-> {"season", "week", "rows": [...]} from the official report page. Raises if the page has no player tables (layout change)."""
    p = _NflParser()
    p.feed(html)
    if not p.tables:
        raise ValueError("nfl.com injury page: no report tables found (page layout changed?)")
    m = re.search(r'<option value="/injuries/league/(\d{4})/(?:reg|post|pre)(\d+)" selected', html)
    season, week = (int(m.group(1)), int(m.group(2))) if m else (None, None)
    rows = []
    for nick, trs, slugs in p.tables:
        team = p.nick_abbr.get(nick)
        if team is None:
            raise ValueError(f"nfl.com injury page: team nickname {nick!r} has no abbreviation")
        for c, slug in zip(trs, slugs):
            rows.append({"source": "nfl", "team": norm_team(team), "name": c[0], "pos": c[1], "body": c[2], "practice": norm_practice(c[3]),
                         "status": norm_status(c[4]), "ts": None, "slug": slug, "espn_id": None})
    return {"season": season, "week": week, "rows": rows}


def parse_espn(raw: bytes) -> dict:
    """-> {"season", "rows": [...], "source_ts"} from ESPN's injuries JSON (status, body part, entry timestamp; no commentary)."""
    d = json.loads(raw)
    rows = []
    for t in d["injuries"]:
        for e in t["injuries"]:
            a = e["athlete"]
            m = next((re.search(r"/id/(\d+)/", l["href"]) for l in a.get("links", []) if "/id/" in l.get("href", "")), None)
            rows.append({"source": "espn", "team": norm_team(a.get("team", {}).get("abbreviation", "")), "name": a["displayName"],
                         "pos": a.get("position", {}).get("abbreviation", ""), "body": (e.get("details") or {}).get("type", "") or "",
                         "practice": "none", "status": norm_status(e["status"]), "ts": e["date"], "slug": None,
                         "espn_id": m.group(1) if m else None, "return": (e.get("details") or {}).get("returnDate")})
    return {"season": d.get("season", {}).get("year"), "rows": rows}


SLEEPER_URL = "https://api.sleeper.app/v1/players/nfl"   # the provider asks for at most one call a day: capture.py enforces it


def parse_sleeper(raw: bytes) -> dict:
    """-> {"rows": [...]} for players with an injury designation. Carries gsis/espn ids where Sleeper has them (used to link names to ids)."""
    d = json.loads(raw)
    rows = []
    for v in d.values():
        if not v.get("injury_status") or not v.get("team"):
            continue
        rows.append({"source": "sleeper", "team": norm_team(v["team"]), "name": v.get("full_name") or "", "pos": v.get("position") or "",
                     "body": v.get("injury_body_part") or "", "practice": "none", "status": norm_status(v["injury_status"]), "ts": None,
                     "slug": None, "espn_id": v.get("espn_id") and str(v["espn_id"]), "gsis_id": v.get("gsis_id")})
    return {"rows": rows}


def sanitize(rows: list[dict]) -> list[dict]:
    """Strip markup characters from text fields: they come from third-party pages and are later shown in the dashboard."""
    for r in rows:
        for k in ("name", "body", "pos", "team"):
            r[k] = re.sub(r"[<>\"`]", "", r.get(k) or "")
    return rows


def content_hash(rows: list[dict]) -> str:
    """Hash of the facts only (sorted rows, no fetch time), so an unchanged page does not look like a new release."""
    import hashlib

    key = json.dumps(sorted((json.dumps(r, sort_keys=True) for r in rows)), separators=(",", ":"))
    return hashlib.sha256(key.encode()).hexdigest()
