"""Point-in-time team tendencies from participation and FTN charting data (formation, personnel, box count, pass rushers, pressure, play action...).

Each team-game gets, for its own offense (`ex_o_*`) and its own defense (`ex_x_*`), the exponentially weighted mean of the SAME measure over the team's earlier games only
(carried across seasons; the row of a game never sees that game or any later one). Games without participation data (for example every 2026 game, because participation is
only published through 2025) simply contribute nothing, so their priors go stale rather than being invented; `ex_n_prior` counts how many earlier games had data.
"""
import re

import polars as pl

from nflml.backtest.dataset import _norm
from nflml.backtest.team_games import schedule_rows
from nflml.data.extra import load_extra
from nflml.features.pit import ewma_prior

HALF_LIFE = 6.0
OFF = ["shotgun", "wr_mean", "te_mean", "rb_mean", "box_mean", "rush_mean", "blitz", "pressure", "ttt", "no_huddle", "motion", "play_action", "rpo", "screen", "oop"]
DEF = ["box_mean", "rush_mean", "blitz", "pressure", "db_mean", "dl_mean", "lb_mean"]
SHOTGUN_FORMS = ["SHOTGUN", "EMPTY", "PISTOL"]
_TOK = re.compile(r"(\d+)\s*(RB|TE|WR|OL|QB|DL|LB|DB)")


def personnel_count(s: str | None, pos: str) -> int | None:
    """Count of a position in a personnel string such as '1 RB, 1 TE, 3 WR' or '4 DL, 2 LB, 5 DB'; None if the string is missing."""
    if not s:
        return None
    return sum(int(n) for n, p in _TOK.findall(s) if p == pos)


def play_table(plays: pl.DataFrame | None = None, part: pl.DataFrame | None = None, ftn: pl.DataFrame | None = None) -> pl.DataFrame:
    """Scrimmage plays (pass and run) joined to participation and charting by game and play id."""
    plays = plays if plays is not None else load_extra("plays")
    part = part if part is not None else load_extra("participation")
    ftn = ftn if ftn is not None else load_extra("ftn")
    p = plays.filter(pl.col("season_type") == "REG").filter(pl.col("play_type").is_in(["pass", "run"]) & (pl.col("two_point_attempt").fill_null(0) != 1)).with_columns(
        _norm("posteam"), _norm("defteam"), (pl.col("play_type") == "pass").alias("is_pass"), pl.col("play_id").cast(pl.Int64))   # play_id is float in plays, int in the others
    keep = [c for c in ("nflverse_game_id", "play_id", "offense_formation", "offense_personnel", "defenders_in_box", "defense_personnel", "number_of_pass_rushers",
                        "time_to_throw", "was_pressure") if c in part.columns]
    part = part.select(keep).rename({"nflverse_game_id": "game_id"}).with_columns(pl.col("play_id").cast(pl.Int64)).unique(["game_id", "play_id"])
    f = ftn.select(pl.col("nflverse_game_id").alias("game_id"), pl.col("nflverse_play_id").cast(pl.Int64).alias("play_id"),
                   *[pl.col(c) for c in ("is_no_huddle", "is_motion", "is_play_action", "is_rpo", "is_screen_pass", "is_qb_out_of_pocket") if c in ftn.columns]
                   ).unique(["game_id", "play_id"])
    p = p.join(part, on=["game_id", "play_id"], how="left").join(f, on=["game_id", "play_id"], how="left")
    cols = {k: pl.col("offense_personnel").map_elements(lambda s, k=k: personnel_count(s, k.upper()), return_dtype=pl.Int8) for k in ("wr", "te", "rb")}
    dcols = {k: pl.col("defense_personnel").map_elements(lambda s, k=k: personnel_count(s, k.upper()), return_dtype=pl.Int8) for k in ("db", "dl", "lb")}
    return p.with_columns(*[v.alias(f"o_{k}") for k, v in cols.items()], *[v.alias(f"d_{k}") for k, v in dcols.items()])


def _agg(p: pl.DataFrame, team_col: str, side: str) -> pl.DataFrame:
    """Per (game, team) averages for one role (offense: posteam; defense: defteam)."""
    b = lambda c: pl.col(c).cast(pl.Float64)
    pass_only = pl.col("is_pass")
    exprs = [
        pl.col("defenders_in_box").mean().alias("box_mean"),
        pl.col("number_of_pass_rushers").filter(pass_only).mean().alias("rush_mean"),
        (b("number_of_pass_rushers").filter(pass_only) >= 5).cast(pl.Float64).mean().alias("blitz"),
        b("was_pressure").filter(pass_only).mean().alias("pressure"),
    ]
    if side == "off":
        exprs += [
            pl.col("offense_formation").is_in(SHOTGUN_FORMS).cast(pl.Float64).mean().alias("shotgun"), b("o_wr").mean().alias("wr_mean"), b("o_te").mean().alias("te_mean"),
            b("o_rb").mean().alias("rb_mean"), pl.col("time_to_throw").filter(pass_only).mean().alias("ttt"), b("is_no_huddle").mean().alias("no_huddle"),
            b("is_motion").mean().alias("motion"), b("is_play_action").filter(pass_only).mean().alias("play_action"), b("is_rpo").mean().alias("rpo"),
            b("is_screen_pass").filter(pass_only).mean().alias("screen"), b("is_qb_out_of_pocket").filter(pass_only).mean().alias("oop"),
        ]
    else:
        exprs += [b("d_db").mean().alias("db_mean"), b("d_dl").mean().alias("dl_mean"), b("d_lb").mean().alias("lb_mean")]
    return p.group_by("game_id", team_col).agg(*exprs).rename({team_col: "team"})


def team_game_extra(plays: pl.DataFrame | None = None, part: pl.DataFrame | None = None, ftn: pl.DataFrame | None = None, sched: pl.DataFrame | None = None,
                    half_life: float = HALF_LIFE) -> pl.DataFrame:
    """One row per team-game (played or not) with the point-in-time priors `ex_o_*`, `ex_x_*` and `ex_n_prior`."""
    s = schedule_rows(sched)
    rows = pl.concat([s.select("game_id", "season", "week", pl.col("home_team").alias("team")), s.select("game_id", "season", "week", pl.col("away_team").alias("team"))])
    p = play_table(plays, part, ftn)
    off, dfn = _agg(p, "posteam", "off"), _agg(p, "defteam", "def")
    tg = rows.join(off.rename({m: f"m_o_{m}" for m in OFF if m in off.columns}), on=["game_id", "team"], how="left")
    tg = tg.join(dfn.rename({m: f"m_x_{m}" for m in DEF if m in dfn.columns}), on=["game_id", "team"], how="left").sort("team", "season", "week")
    tg = tg.with_columns(pl.col("m_o_box_mean").is_not_null().cast(pl.Int32).alias("_has"))
    for m in OFF:
        tg = ewma_prior(tg, f"m_o_{m}", "team", half_life, f"ex_o_{m}")
    for m in DEF:
        tg = ewma_prior(tg, f"m_x_{m}", "team", half_life, f"ex_x_{m}")
    pri = [f"ex_o_{m}" for m in OFF] + [f"ex_x_{m}" for m in DEF]
    # a game with no data (every 2026 game; participation stops at 2025) would get a null prior: carry the last known prior forward and say how stale it is
    tg = tg.with_columns(pl.col(c).forward_fill().over("team") for c in pri)
    tg = tg.with_columns(pl.col("_has").cum_sum().shift(1).over("team").fill_null(0).alias("ex_n_prior"), pl.int_range(pl.len()).over("team").alias("_i"))
    tg = tg.with_columns(pl.when(pl.col("_has") == 1).then(pl.col("_i")).forward_fill().over("team").shift(1).over("team").alias("_last"))
    tg = tg.with_columns((pl.col("_i") - pl.col("_last") - 1).fill_null(99).alias("ex_gap"))        # games since the last game that had data (0 = the previous game had it)
    return tg.select("game_id", "season", "week", "team", "ex_n_prior", "ex_gap", *pri)


def coverage_report(plays: pl.DataFrame | None = None, part: pl.DataFrame | None = None, ftn: pl.DataFrame | None = None) -> pl.DataFrame:
    """Per season: scrimmage plays and the share with participation, box count, personnel, pass-rusher count, time to throw and FTN charting."""
    p = play_table(plays, part, ftn)
    return p.group_by("season").agg(
        pl.len().alias("plays"), pl.col("defenders_in_box").is_not_null().mean().alias("box"), pl.col("offense_personnel").is_not_null().mean().alias("off_personnel"),
        pl.col("number_of_pass_rushers").filter(pl.col("is_pass")).is_not_null().mean().alias("rushers_on_pass"), pl.col("time_to_throw").filter(pl.col("is_pass")).is_not_null().mean().alias("ttt_on_pass"),
        pl.col("is_play_action").is_not_null().mean().alias("ftn")).sort("season")
