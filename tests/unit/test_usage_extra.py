import polars as pl

from nflml.backtest.usage_extra import player_snap_table


def _toy(boost_week3: bool):
    rows, prows = [], []
    pid = 0
    for wk in (1, 2, 3):
        for i in range(10):
            pid += 1
            on = "A1;A2" if not (boost_week3 and wk == 3) else "A1"      # in week 3 player A2 is off the field
            rows.append(("g%d" % wk, pid, 2020, wk, "REG", "run" if i % 2 else "pass", 0, "ATL"))
            prows.append(("g%d" % wk, pid, on))
    plays = pl.DataFrame(rows, schema=["game_id", "play_id", "season", "week", "season_type", "play_type", "two_point_attempt", "posteam"], orient="row")
    part = pl.DataFrame(prows, schema=["nflverse_game_id", "play_id", "offense_players"], orient="row")
    return plays, part


def test_priors_never_see_the_current_or_later_game():
    a = player_snap_table(*_toy(False)).filter(pl.col("player_id") == "A2").sort("week")
    b = player_snap_table(*_toy(True)).filter(pl.col("player_id") == "A2").sort("week")
    # A2 vanishes in week 3 of the perturbed data; weeks 1 and 2 priors are identical and week 1 has none
    assert a["on_prior"][0] is None
    assert a.filter(pl.col("week") == 2)["on_prior"][0] == b.filter(pl.col("week") == 2)["on_prior"][0]
    assert a.filter(pl.col("week") == 3).height == 1 and b.filter(pl.col("week") == 3).height == 0
