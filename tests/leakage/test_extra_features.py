"""Participation/charting features: a game's prior must not depend on that game or any later one; the personnel parser is checked on its own."""
import polars as pl
import pytest

from nflml.backtest.extra_features import personnel_count, team_game_extra
from nflml.backtest.team_games import schedule_rows


def test_personnel_parser():
    assert personnel_count("1 RB, 1 TE, 3 WR", "WR") == 3
    assert personnel_count("1 RB, 1 TE, 3 WR", "TE") == 1
    assert personnel_count("2 RB, 2 TE, 1 WR", "RB") == 2
    assert personnel_count("4 DL, 2 LB, 5 DB", "DB") == 5 and personnel_count("4 DL, 2 LB, 5 DB", "LB") == 2
    assert personnel_count("1 RB, 1 TE", "WR") == 0 and personnel_count(None, "WR") is None and personnel_count("", "WR") is None


@pytest.fixture(scope="module")
def base():
    from nflml.config import settings
    from nflml.data.extra import EXTRA_DIR

    if not (EXTRA_DIR / "participation").exists() or not (settings.raw_dir / "schedules.parquet").exists():
        pytest.skip("needs `uv run nflml ingest` and `uv run nflml extra` (CI has no data directory)")
    from nflml.data.extra import load_extra

    sched = schedule_rows()
    plays, part, ftn = load_extra("plays"), load_extra("participation"), load_extra("ftn")
    t = team_game_extra(plays, part, ftn, sched)
    row = sched.filter((pl.col("season") == 2023) & (pl.col("week") == 10)).row(0, named=True)
    return sched, plays, part, ftn, t, row["game_id"], row["gameday"]


def test_a_games_prior_ignores_that_games_own_participation_and_charting(base):
    sched, plays, part, ftn, t, gid, day = base
    part2 = part.with_columns(pl.when(pl.col("nflverse_game_id") == gid).then(pl.col("defenders_in_box") + 3).otherwise(pl.col("defenders_in_box")).alias("defenders_in_box"))
    ftn2 = ftn.with_columns(pl.when(pl.col("nflverse_game_id") == gid).then(~pl.col("is_play_action")).otherwise(pl.col("is_play_action")).alias("is_play_action"))
    t2 = team_game_extra(plays, part2, ftn2, sched)
    own = pl.col("game_id") == gid
    assert t.filter(own).equals(t2.filter(own)), "a game's prior changed when only that game's own participation and charting changed"
    early = sched.filter(pl.col("gameday") < day)["game_id"]
    assert t.filter(pl.col("game_id").is_in(early.implode())).equals(t2.filter(pl.col("game_id").is_in(early.implode())))
    later = sched.filter(pl.col("gameday") > day)["game_id"]
    assert not t.filter(pl.col("game_id").is_in(later.implode())).equals(t2.filter(pl.col("game_id").is_in(later.implode()))), "the perturbation never reached later games (vacuous test)"
