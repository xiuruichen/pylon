"""Point-in-time team and game tables for the game-results models.

Every feature of a game uses ONLY games that kicked off earlier (EWMA over each team's previous games, carried across seasons). Outcomes of the
game itself, and anything later, never enter its row; `tests/leakage/test_team_games.py` perturbs the data to prove it.

One row per team-game (`team_game_features`), then one row per game from the home team's view (`game_table`). The market columns (spread, total,
moneylines) are kept apart from the football features so market-free and market-augmented models can be compared fairly.
"""
import polars as pl

from nflml.backtest.dataset import _norm, _raw
from nflml.data.pbp import load_pbp
from nflml.features.pit import ewma_prior

HALF_LIFE = 6.0        # games; team form (chosen on development seasons 2018-2023 only, see docs/results/games.md)
QB_HALF_LIFE = 14.0    # games; quarterback form
METRICS = ["epa", "epa_pass", "epa_run", "sr", "sack_rate", "to_rate", "pass_rate", "plays"]
LG_TEAM = ("pts",)


def pbp_team_games(pbp: pl.DataFrame | None = None) -> pl.DataFrame:
    """Offensive summary of each team in each regular-season game (scrimmage passes and runs; kneels and spikes are other play types)."""
    d = (pbp if pbp is not None else load_pbp(long=True)).filter(
        (pl.col("season_type") == "REG") & pl.col("posteam").is_not_null() & pl.col("play_type").is_in(["pass", "run"]) & pl.col("epa").is_not_null()
        & (pl.col("two_point_attempt").fill_null(0) != 1))
    d = d.with_columns(_norm("posteam"), (pl.col("play_type") == "pass").alias("is_pass"),
                       (pl.col("interception").fill_null(0) + pl.col("fumble_lost").fill_null(0)).alias("to"))
    return d.group_by("game_id", "posteam").agg(
        pl.len().alias("plays"), pl.col("epa").mean().alias("epa"),
        pl.col("epa").filter(pl.col("is_pass")).mean().alias("epa_pass"), pl.col("epa").filter(~pl.col("is_pass")).mean().alias("epa_run"),
        pl.col("success").mean().alias("sr"), (pl.col("sack").fill_null(0).sum() / pl.col("is_pass").sum()).alias("sack_rate"),
        (pl.col("to").sum() / pl.len()).alias("to_rate"), pl.col("is_pass").mean().alias("pass_rate"),
    ).rename({"posteam": "team"})


def qb_games(pbp: pl.DataFrame | None = None) -> pl.DataFrame:
    """EPA per pass play of each passer in each game (sacks are attributed to the passer by nflverse)."""
    d = (pbp if pbp is not None else load_pbp(long=True)).filter(
        (pl.col("season_type") == "REG") & (pl.col("play_type") == "pass") & pl.col("passer_player_id").is_not_null() & pl.col("epa").is_not_null())
    return d.group_by("game_id", "passer_player_id").agg(pl.col("epa").mean().alias("qb_epa"), pl.len().alias("qb_n")).rename({"passer_player_id": "qb_id"})


def schedule_rows(sched: pl.DataFrame | None = None) -> pl.DataFrame:
    """Regular-season games (played or not) with teams normalised; margin is home minus away, null until played."""
    s = (sched if sched is not None else _raw("schedules")).filter(pl.col("game_type") == "REG").with_columns(_norm("home_team"), _norm("away_team"))
    return s.with_columns(pl.col("gameday").cast(pl.Utf8).str.to_date()).sort("season", "week", "gameday", "game_id")   # idempotent: already-dated input passes through


def team_game_features(pbp: pl.DataFrame | None = None, sched: pl.DataFrame | None = None, half_life: float = HALF_LIFE) -> pl.DataFrame:
    s = schedule_rows(sched)
    pg = pbp_team_games(pbp)
    home = s.select("game_id", "season", "week", "gameday", pl.col("home_team").alias("team"), pl.col("away_team").alias("opp"), pl.lit(True).alias("is_home"),
                    pl.col("home_score").alias("pts"), pl.col("away_score").alias("opp_pts"), pl.col("home_rest").alias("rest"),
                    pl.col("home_qb_id").alias("qb_id"))
    away = s.select("game_id", "season", "week", "gameday", pl.col("away_team").alias("team"), pl.col("home_team").alias("opp"), pl.lit(False).alias("is_home"),
                    pl.col("away_score").alias("pts"), pl.col("home_score").alias("opp_pts"), pl.col("away_rest").alias("rest"),
                    pl.col("away_qb_id").alias("qb_id"))
    tg = pl.concat([home, away]).join(pg, on=["game_id", "team"], how="left")
    opp = pg.rename({"team": "opp", **{m: f"d_{m}" for m in METRICS}})
    tg = tg.join(opp, on=["game_id", "opp"], how="left").sort("team", "season", "week")
    # a team's points scored/allowed are metrics too
    tg = tg.with_columns(pl.col("pts").alias("m_pts"), pl.col("opp_pts").alias("d_m_pts"))
    for m in METRICS:
        tg = ewma_prior(tg, m, "team", half_life, f"o_{m}")
        tg = ewma_prior(tg, f"d_{m}", "team", half_life, f"x_{m}")
    tg = ewma_prior(tg, "m_pts", "team", half_life, "o_pts")
    tg = ewma_prior(tg, "d_m_pts", "team", half_life, "x_pts")
    tg = tg.with_columns(pl.col("pts").is_not_null().cast(pl.Int32).alias("_played"))
    tg = tg.with_columns(pl.col("_played").cum_sum().shift(1).over("team").fill_null(0).alias("n_prior")).drop("_played")
    # quarterback form: his own previous games (any team), and whether the starter changed from the team's previous game
    qg = qb_games(pbp).join(s.select("game_id", "season", "week"), on="game_id", how="left")
    qg = qg.sort("qb_id", "season", "week")
    qg = ewma_prior(qg, "qb_epa", "qb_id", QB_HALF_LIFE, "qb_epa_prior")
    qg = qg.with_columns(pl.col("qb_n").cum_sum().shift(1).over("qb_id").fill_null(0).alias("qb_n_prior"))
    tg = tg.join(qg.select("game_id", "qb_id", "qb_epa_prior", "qb_n_prior"), on=["game_id", "qb_id"], how="left")
    tg = tg.sort("team", "season", "week").with_columns(
        (pl.col("qb_id") != pl.col("qb_id").shift(1).over("team")).fill_null(False).alias("qb_changed"))
    # tidy fills (league-level means are NOT used: fills are null so the models see "no history"; trees handle it, linear models impute in-fold)
    return tg.drop("m_pts", "d_m_pts")


def game_table(pbp: pl.DataFrame | None = None, sched: pl.DataFrame | None = None, half_life: float = HALF_LIFE) -> pl.DataFrame:
    """One row per game: home/away features, differences, context, outcomes (null if unplayed) and the market."""
    s = schedule_rows(sched)
    tg = team_game_features(pbp, s, half_life)
    feat = [c for c in tg.columns if c.startswith(("o_", "x_")) or c in ("n_prior", "qb_epa_prior", "qb_n_prior", "qb_changed", "rest")]
    h = tg.filter(pl.col("is_home")).select("game_id", *[pl.col(c).alias(f"h_{c}") for c in feat])
    a = tg.filter(~pl.col("is_home")).select("game_id", *[pl.col(c).alias(f"a_{c}") for c in feat])
    g = s.select("game_id", "season", "week", "gameday", "home_team", "away_team", "home_score", "away_score", "spread_line", "total_line", "home_moneyline",
                 "away_moneyline", "div_game", "roof", "temp", "wind", "home_qb_name", "away_qb_name").join(h, on="game_id").join(a, on="game_id")
    g = g.with_columns(
        (pl.col("home_score") - pl.col("away_score")).alias("margin"), (pl.col("home_score") + pl.col("away_score")).alias("total"),
        pl.when(pl.col("home_score") > pl.col("away_score")).then(1.0).when(pl.col("home_score") < pl.col("away_score")).then(0.0)
          .when(pl.col("home_score").is_not_null()).then(0.5).otherwise(None).alias("home_win"),
        (pl.col("roof").is_in(["dome", "closed"])).alias("indoors"),
        (pl.col("h_rest") - pl.col("a_rest")).alias("rest_diff"),
    )
    for m in METRICS + ["pts"]:     # matchup differences: home offense vs away defense, away offense vs home defense
        g = g.with_columns((pl.col(f"h_o_{m}") - pl.col(f"a_x_{m}")).alias(f"hv_{m}"), (pl.col(f"a_o_{m}") - pl.col(f"h_x_{m}")).alias(f"av_{m}"))
    return g.sort("season", "week", "gameday", "game_id")


def devig_home_prob(home_ml: pl.Expr, away_ml: pl.Expr) -> pl.Expr:
    """Home win probability from American moneylines with the bookmaker margin removed proportionally."""
    def imp(ml):
        return pl.when(ml < 0).then(-ml / (-ml + 100.0)).otherwise(100.0 / (ml + 100.0))
    ph, pa = imp(home_ml), imp(away_ml)
    return ph / (ph + pa)
