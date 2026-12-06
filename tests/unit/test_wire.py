"""The injury-report wire: parsers, status vocabulary, change feed and player join. No network: tiny saved fixtures."""
import json

import pytest

from nflml.wire import feed, sources as S

HTML = """<html><body><select><option value="/injuries/league/2026/reg13" selected>2026</option></select>
<div class="nfl-c-matchup-strip__team"><span class="nfl-c-matchup-strip__team-abbreviation"> KC </span><a class="nfl-c-matchup-strip__team-fullname"> Chiefs </a></div>
<div class="nfl-c-matchup-strip__team"><span class="nfl-c-matchup-strip__team-abbreviation"> LAR </span><a class="nfl-c-matchup-strip__team-fullname"> Rams </a></div>
<div class="nfl-t-stats__title"><div class="d3-o-section-sub-title"><span>Chiefs</span></div></div>
<table class="d3-o-table d3-o-reports--detailed"><thead><tr><th>Player</th></tr></thead><tbody>
<tr><td><a href="/players/joshua-ezeudu/"> Joshua Ezeudu </a></td><td>G</td><td>Foot</td><td>Limited Participation in Practice</td><td>Questionable</td></tr>
<tr><td><a href="/players/noah-gray/"> Noah Gray </a></td><td>TE</td><td></td><td>Full Participation in Practice</td><td></td></tr></tbody></table>
<div class="nfl-t-stats__title"><div class="d3-o-section-sub-title"><span>Rams</span></div></div>
<table class="d3-o-table d3-o-reports--detailed"><tbody>
<tr><td><a href="/players/a-b/"> Ab Cd </a></td><td>WR</td><td>Knee</td><td>Did Not Participate In Practice</td><td>Out</td></tr></tbody></table></body></html>"""

ESPN = json.dumps({"season": {"year": 2026}, "injuries": [{"displayName": "Chicago Bears", "injuries": [
    {"status": "Out", "date": "2026-12-06T17:01Z", "details": {"type": "Shoulder", "returnDate": "2026-12-13"},
     "athlete": {"displayName": "Kyler Gordon", "position": {"abbreviation": "CB"}, "team": {"abbreviation": "CHI"},
                 "links": [{"href": "https://www.espn.com/nfl/player/_/id/4361093/kyler-gordon"}]}}]}]})


def test_parse_nfl_rows_and_team_alias():
    r = S.parse_nfl(HTML)
    assert (r["season"], r["week"]) == (2026, 13)
    rows = {x["name"]: x for x in r["rows"]}
    assert rows["Joshua Ezeudu"]["team"] == "KC" and rows["Joshua Ezeudu"]["practice"] == "limited" and rows["Joshua Ezeudu"]["status"] == "questionable"
    assert rows["Noah Gray"]["status"] == "none" and rows["Ab Cd"]["team"] == "LA" and rows["Ab Cd"]["practice"] == "dnp"


def test_parse_nfl_layout_change_fails_loudly():
    with pytest.raises(ValueError):
        S.parse_nfl("<html><body>nothing here</body></html>")


def test_unknown_status_fails_loudly():
    with pytest.raises(ValueError):
        S.norm_status("Maybe Tomorrow")
    with pytest.raises(ValueError):
        S.norm_practice("Sat Out For Fun")


def test_parse_espn_keeps_facts_not_commentary():
    r = S.parse_espn(ESPN.encode())
    row = r["rows"][0]
    assert row["espn_id"] == "4361093" and row["status"] == "out" and row["ts"] == "2026-12-06T17:01Z" and "comment" not in json.dumps(row).lower()


def test_content_hash_ignores_row_order_and_changes_with_facts():
    a, b = {"x": 1}, {"x": 2}
    assert S.content_hash([a, b]) == S.content_hash([b, a]) and S.content_hash([a]) != S.content_hash([b])


def snap(t, rows, week=13, source="nfl"):
    return {"source": source, "fetched_at": t, "season": 2026, "week": week, "hash": "h" + t, "rows": rows}


def row(name, practice="full", status="none", team="KC", **kw):
    return {"source": "nfl", "team": team, "name": name, "pos": "WR", "body": "", "practice": practice, "status": status, **kw}


def test_events_downgrade_upgrade_listed_cleared():
    s1 = snap("2026-12-03T20:00:00+00:00", [row("A One", "limited", "questionable"), row("B Two", "full"), row("C Three", "limited", "questionable")])
    s2 = snap("2026-12-04T20:00:00+00:00", [row("A One", "dnp", "out"), row("B Two", "full", "questionable"), row("D Four", "dnp", "out")])
    ev = feed.build_events([s1, s2])
    kinds = {(e["name"], e["kind"]) for e in ev}
    assert ("A One", "downgrade") in kinds and ("A One", "practice") in kinds
    assert ("B Two", "downgrade") in kinds and ("D Four", "listed") in kinds and ("C Three", "cleared") in kinds
    a = next(e for e in ev if e["name"] == "A One" and e["kind"] == "downgrade")
    assert (a["old"], a["new"], a["step"]) == ("questionable", "out", 2)


def test_first_snapshot_is_baseline_and_week_change_resets():
    s1 = snap("2026-12-03T20:00:00+00:00", [row("A One", "dnp", "out")], week=13)
    assert feed.build_events([s1]) == []
    s2 = snap("2026-12-10T20:00:00+00:00", [row("A One", "full", "none")], week=14)
    assert feed.build_events([s1, s2]) == []   # a new week's report is a new baseline, not "cleared"


def test_resolver_exact_team_and_name_only_no_fuzzy():
    r = feed.Resolver([{"gsis_id": "g1", "name": "Marvin Harrison Jr.", "team": "ARI", "espn_id": "55"},
                       {"gsis_id": "g2", "name": "Mike Williams", "team": "NYJ"}, {"gsis_id": "g3", "name": "Mike Williams", "team": "NYJ"}])
    assert r.resolve({"name": "Marvin Harrison", "team": "ARI"}) == "g1"          # suffix-insensitive exact match
    assert r.resolve({"name": "Anyone", "team": "ARI", "espn_id": "55"}) == "g1"   # id wins
    assert r.resolve({"name": "Mike Williams", "team": "NYJ"}) is None             # two players: ambiguous, left unmatched
    assert r.resolve({"name": "Marvin Harrison", "team": "DAL"}) is None           # wrong team: no name-only fallback


def test_poll_logs_archives_only_on_change(tmp_path, monkeypatch):
    from nflml.config import settings
    from nflml.wire import capture

    monkeypatch.setattr(settings, "data_dir", tmp_path)
    fetch = lambda url: HTML.encode()
    r1 = capture.poll_source("nfl", fetch=fetch, force=True)
    r2 = capture.poll_source("nfl", fetch=fetch, force=True)
    assert r1["changed"] and not r2["changed"] and r1["rows"] == 3
    assert len(list((tmp_path / "wire" / "snap").glob("nfl_*.json"))) == 1   # unchanged page: logged, not re-archived
    bad = capture.poll_source("nfl", fetch=lambda u: b"<html></html>", force=True)
    assert bad["error"] and len(capture.read_polls()) == 3   # a layout failure is logged, never raised


def test_wire_update_rules():
    from datetime import datetime, timezone

    from nflml.wire import update as U

    tab = {"level": {2: (68, 100), 4: (0, 100)}, "cell": {(2, 2, "WR"): (30, 50)}}
    v, n = U.lookup(tab, 2, 2, "WR")
    assert n == 50 and abs(v - (30 + 10 * 0.68) / 60) < 1e-9          # cell rate shrunk toward the designation level
    assert U.lookup(tab, 4, 3, "RB")[0] == 0.0                          # an 'out' designation has never played in the lookup
    res = feed.Resolver([{"gsis_id": "g1", "name": "A One", "team": "KC"}, {"gsis_id": "g2", "name": "B Two", "team": "KC"}, {"gsis_id": "g3", "name": "C Three", "team": "DAL"}])
    rows = [row("A One", "limited", "questionable")] + [row(f"X{i}", "dnp", "out") for i in range(12)] + [row("C Three", "limited", "out", team="DAL")]
    snaps = [snap("2026-12-05T21:00:00+00:00", rows)]
    mk = lambda i, t: {"id": i, "name": i, "team": t, "pos": "WR", "p_active": 0.9, "stack": 10.0, "expected": 9.0}
    fc = {"season": 2026, "week": 13, "generated_at": "2026-12-05T03:00:00+00:00", "model_version": "stacker-v2", "players": [mk("g1", "KC"), mk("g2", "KC"), mk("g3", "DAL")]}
    ko = {"KC": datetime(2026, 12, 6, 18, 0, tzinfo=timezone.utc), "DAL": datetime(2026, 12, 6, 15, 0, tzinfo=timezone.utc)}
    out = U.make_update(fc, snaps, tab, ko, datetime(2026, 12, 6, 16, 0, tzinfo=timezone.utc), res)
    by = {p["id"]: p for p in out["players"]}
    assert abs(by["g1"]["p_active"] - 0.9) > 0.01 and by["g1"]["p_active_forecast"] == 0.9 and abs(by["g1"]["expected"] - 10 * by["g1"]["p_active"]) < 1e-9
    assert by["g2"]["wire"] == {"unchanged": True}                      # not on the report: untouched
    assert by["g3"]["wire"] == {"locked": True} and by["g3"]["p_active"] == 0.9   # kicked off already: untouched and excluded from scoring
    # a practice-only report (almost no game designations) must not change anything
    practice_only = [snap("2026-12-03T21:00:00+00:00", [row("A One", "limited", "none")] * 3)]
    assert U.make_update(fc, practice_only, tab, ko, datetime(2026, 12, 4, tzinfo=timezone.utc), res) is None


def test_checker_fixes():
    # board shows the most serious designation any source has
    s_nfl = {"source": "nfl", "fetched_at": "2026-12-02T20:00:00+00:00", "season": 2026, "week": 13, "hash": "a", "rows": [row("A One", "limited", "none")]}
    s_espn = {"source": "espn", "fetched_at": "2026-12-02T20:01:00+00:00", "season": 2026, "week": None, "hash": "b", "rows": [row("A One", "none", "out", source="espn")]}
    assert feed.board([s_nfl, s_espn])[0]["status"] == "out"
    # a row vanishing is 'cleared', never a practice change
    a = snap("2026-12-03T20:00:00+00:00", [row("A One", "limited", "questionable")])
    b = snap("2026-12-04T20:00:00+00:00", [])
    assert {e["kind"] for e in feed.build_events([a, b])} == {"cleared"}
    # a table with no team title fails loudly instead of borrowing the previous team's
    with pytest.raises(ValueError):
        S.parse_nfl(HTML.replace('<div class="nfl-t-stats__title"><div class="d3-o-section-sub-title"><span>Rams</span></div></div>', ""))
    # markup characters from third-party pages are stripped before they can reach the dashboard
    assert S.sanitize([{"name": 'A<img src=x onerror="y">', "body": "", "pos": "", "team": "KC"}])[0]["name"] == "Aimg src=x onerror=y"
