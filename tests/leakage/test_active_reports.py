"""An injury report stamped on or after gameday must never reach the P(active) model."""
import datetime as dt

import polars as pl

from nflml.models import active


def test_late_reports_are_dropped(monkeypatch):
    inj = pl.DataFrame({
        "season": [2024, 2024, 2024], "week": [5, 5, 5], "player_id": ["a", "b", "c"],
        "report_code": [4, 4, 2], "practice_code": [3, 3, 2],
        "report_date": [dt.date(2024, 10, 4), dt.date(2024, 10, 6), dt.date(2024, 10, 7)],  # day before / day of / day after
    }).with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32),
                    pl.col("report_code").cast(pl.Int32), pl.col("practice_code").cast(pl.Int32))
    monkeypatch.setattr(active, "injury_table", lambda: inj)
    ev = pl.DataFrame({
        "season": [2024] * 4, "week": [5] * 4, "player_id": ["a", "b", "c", "d"], "position": ["WR"] * 4,
        "gameday": [dt.date(2024, 10, 6)] * 4, "ecr_rank": [1.0, None, 3.0, 4.0],
    }).with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
    out = active.add_features(ev).sort("player_id")
    assert out["report_code"].to_list() == [4, 0, 0, 0]      # only the strictly-earlier report survives
    assert out["listed"].to_list() == [True, False, False, False]
    assert out["report_late"].to_list() == [False, True, True, False]
    assert out["ecr_missing"].to_list() == [False, True, False, False]


def test_listed_from_row_survives_missing_report_dates(monkeypatch):
    """p-active-v2: `listed` means a report row exists, so a null date_modified (2025-2026) no longer makes every row unlisted."""
    inj = pl.DataFrame({"season": [2026, 2026], "week": [13, 13], "player_id": ["a", "b"], "report_code": [2, 4], "practice_code": [2, 3],
                        "report_date": [None, dt.date(2026, 12, 6)], }, schema_overrides={"report_date": pl.Date}).with_columns(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), pl.col("report_code").cast(pl.Int32), pl.col("practice_code").cast(pl.Int32))
    monkeypatch.setattr(active, "injury_table", lambda: inj)
    ev = pl.DataFrame({"season": [2026] * 3, "week": [13] * 3, "player_id": ["a", "b", "c"], "position": ["WR"] * 3,
                       "gameday": [dt.date(2026, 12, 6)] * 3, "ecr_rank": [1.0, 2.0, 3.0]}).with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
    old = active.add_features(ev).sort("player_id")
    new = active.add_features(ev, listed_from_row=True).sort("player_id")
    assert old["listed"].to_list() == [False, False, False]
    assert new["listed"].to_list() == [True, False, False]       # b's report is stamped on gameday: still treated as unknown
    assert "_has_row" not in new.columns


def test_history_features_ignore_own_row_and_duplicate_team_rows(monkeypatch):
    """p-active-v3 history features use only strictly earlier weeks. The table can hold one player-week on two teams (stale rosters): the twin row's
    outcome must not leak into the other row's features, and a missing earlier week is null, not 0."""
    inj = pl.DataFrame({"season": [2026, 2026, 2026], "week": [10, 11, 12], "player_id": ["a"] * 3, "report_code": [2, 2, 4], "practice_code": [2, 2, 3],
                        "report_date": [None] * 3}, schema_overrides={"report_date": pl.Date}).with_columns(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), pl.col("report_code").cast(pl.Int32), pl.col("practice_code").cast(pl.Int32))
    monkeypatch.setattr(active, "injury_table", lambda: inj)
    mk = lambda wk, pl_: pl.DataFrame({"season": [2026] * len(wk), "week": wk, "player_id": ["a"] * len(wk), "played": pl_}).with_columns(pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32))
    f = lambda df: df.select(active.HISTORY_FEATURES).rows()
    a = f(active.add_history(mk([9, 10, 11, 12], [True, False, True, True])))
    b = f(active.add_history(mk([9, 10, 11, 12], [True, False, True, False])))
    assert a[3] == b[3] == (2, 2, 0, 1)                      # the row's own outcome never enters its own features
    assert a[0][2] is None and a[0][3] is None               # no earlier week: null, not "never missed"
    # week 11 appears twice (two teams, one played one did not): week 12's features must treat the week as played, and week 11's own row must not see its twin
    dup = f(active.add_history(mk([9, 10, 11, 11, 12], [True, False, True, False, True])))
    assert dup[2][2:] == dup[3][2:] == (1, 1) and dup[4][2:] == (0, 1)
