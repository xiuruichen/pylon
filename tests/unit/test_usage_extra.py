import polars as pl

from nflml.backtest.usage_extra import add_extras, player_snap_table


def _toy(a2_plays_week3: bool):
    rows, prows = [], []
    pid = 0
    for wk in (1, 2, 3):
        for i in range(10):
            pid += 1
            on = "A1;A2" if (a2_plays_week3 or wk < 3) else "A1"
            rows.append(("g%d" % wk, pid, 2020, wk, "REG", "run" if i % 2 else "pass", 0, "ATL"))
            prows.append(("g%d" % wk, pid, on))
    plays = pl.DataFrame(rows, schema=["game_id", "play_id", "season", "week", "season_type", "play_type", "two_point_attempt", "posteam"], orient="row")
    part = pl.DataFrame(prows, schema=["nflverse_game_id", "play_id", "offense_players"], orient="row")
    return plays, part


def _ros():
    return pl.DataFrame({"season": [2020] * 6, "week": [1, 2, 3, 1, 2, 3], "team": ["ATL"] * 6, "player_id": ["A2"] * 3 + ["A1"] * 3})


def _depth():
    return pl.DataFrame(schema={"season": pl.Int64, "week": pl.Int64, "team": pl.Utf8, "player_id": pl.Utf8, "depth_rank": pl.Float64})


def test_prior_uses_only_strictly_earlier_games_and_survives_a_missing_current_row():
    a = add_extras(_ros(), player_snap_table(*_toy(True)), _depth()).filter(pl.col("player_id") == "A2").sort("week")
    b = add_extras(_ros(), player_snap_table(*_toy(False)), _depth()).filter(pl.col("player_id") == "A2").sort("week")
    assert a["on_prior"][0] is None                                     # week 1: no history
    assert a["on_prior"][1] == b["on_prior"][1]                         # week 2 never sees week 3
    # week 3: the prior is the same whether or not he played week 3, and it is not null when he has no week-3 row (no information leaks through the missing row)
    assert a["on_prior"][2] == b["on_prior"][2] and b["on_prior"][2] is not None
    assert a["last_on"][2] == b["last_on"][2]
