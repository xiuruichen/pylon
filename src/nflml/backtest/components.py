"""Per team-game observation components for the multi-component rating filters (chunk 4).

Each component maps onto one knob of the drive simulator, so that a team's offense rating and the opponent's defense rating can set the knob directly:
  pass_ypd   net yards per dropback (sacks included), weight = dropbacks
  rush_ypc   yards per carry, weight = carries
  sack_rate  sacks per dropback, weight = dropbacks
  int_rate   interceptions per pass attempt, weight = attempts
  fum_rate   fumbles lost per scrimmage play, weight = plays
  pass_rate  dropbacks per play in neutral game states (win probability 0.2 to 0.8, first three quarters), weight = neutral plays
  drives     offensive possessions in the game, weight = 1
All are observed after the game, so they enter the filter only through earlier weeks (the filter is point-in-time by construction).

The filter's priors are written on the points scale (noise about 9, league level 22). Each component is therefore affinely rescaled: y' = 22 + (y - m) * 9 / s
with (m, s) fixed from seasons before 2018, so that no development or test season influences the scaling.
"""
import polars as pl

from nflml.backtest.team_games import schedule_rows

COMPONENTS = ("pass_ypd", "rush_ypc", "sack_rate", "int_rate", "fum_rate", "pass_rate", "drives")
SCALE_THROUGH = 2017


def team_game_components(pbp: pl.DataFrame) -> pl.DataFrame:
    d = pbp.filter((pl.col("season_type") == "REG") & pl.col("posteam").is_not_null() & pl.col("play_type").is_in(["pass", "run"]) & pl.col("down").is_not_null()
                   & (pl.col("two_point_attempt").fill_null(0) != 1) & pl.col("yards_gained").is_not_null())
    d = d.with_columns((pl.col("play_type") == "pass").alias("db"), (pl.col("play_type") == "run").alias("ru"),
                       ((pl.col("wp").is_between(0.2, 0.8)) & (pl.col("qtr") <= 3)).alias("neutral"))
    g = d.group_by("game_id", "posteam").agg(
        pl.col("db").sum().alias("n_db"), pl.col("ru").sum().alias("n_ru"), pl.len().alias("n_pl"),
        pl.when(pl.col("db")).then(pl.col("yards_gained")).otherwise(0).sum().alias("yd_db"),
        pl.when(pl.col("ru")).then(pl.col("yards_gained")).otherwise(0).sum().alias("yd_ru"),
        pl.col("sack").fill_null(0).sum().alias("n_sack"),
        pl.col("pass_attempt").fill_null(0).sum().alias("n_att"),
        pl.col("interception").fill_null(0).sum().alias("n_int"),
        pl.col("fumble_lost").fill_null(0).sum().alias("n_fum"),
        (pl.col("neutral") & pl.col("db")).sum().alias("nu_db"), pl.col("neutral").sum().alias("nu_n"),
        pl.col("fixed_drive").n_unique().alias("n_drives"))
    safe = lambda a, b: pl.when(b > 0).then(a / b).otherwise(None)
    return g.select(
        "game_id", pl.col("posteam").alias("team"),
        safe(pl.col("yd_db"), pl.col("n_db")).alias("pass_ypd"), pl.col("n_db").alias("w_pass_ypd"),
        safe(pl.col("yd_ru"), pl.col("n_ru")).alias("rush_ypc"), pl.col("n_ru").alias("w_rush_ypc"),
        safe(pl.col("n_sack"), pl.col("n_db")).alias("sack_rate"), pl.col("n_db").alias("w_sack_rate"),
        safe(pl.col("n_int"), pl.col("n_att")).alias("int_rate"), pl.col("n_att").alias("w_int_rate"),
        safe(pl.col("n_fum"), pl.col("n_pl")).alias("fum_rate"), pl.col("n_pl").alias("w_fum_rate"),
        safe(pl.col("nu_db"), pl.col("nu_n")).alias("pass_rate"), pl.col("nu_n").alias("w_pass_rate"),
        pl.col("n_drives").cast(pl.Float64).alias("drives"), pl.lit(1.0).alias("w_drives"))


def scale_constants(tg: pl.DataFrame, sched: pl.DataFrame | None = None) -> dict:
    """(m, s) per component from seasons up to SCALE_THROUGH: weighted mean m and s = sd of y times sqrt(w), the noise scale at unit weight."""
    s = schedule_rows(sched).select("game_id", "season")
    tg = tg.join(s, on="game_id").filter(pl.col("season") <= SCALE_THROUGH)
    out = {}
    for c in COMPONENTS:
        w = tg[f"w_{c}"].cast(pl.Float64)
        y = tg[c]
        ok = y.is_not_null() & (w > 0)
        y, w = y.filter(ok), w.filter(ok)
        m = float((y * w).sum() / w.sum())
        out[c] = {"m": m, "s": float(((((y - m) ** 2) * w).sum() / len(y)) ** 0.5)}
    return out


def component_obs(tg: pl.DataFrame, comp: str, const: dict, sched: pl.DataFrame | None = None) -> pl.DataFrame:
    """Game rows in the filter's input format (season, week, game_id, home_team, away_team, y_home, y_away, w_home, w_away), rescaled to the points scale."""
    s = schedule_rows(sched).select("season", "week", "game_id", "home_team", "away_team")
    m, sc = const[comp]["m"], const[comp]["s"]
    f = lambda col: 22 + (pl.col(col) - m) * 9.0 / sc
    h = tg.select("game_id", pl.col("team").alias("home_team"), f(comp).alias("y_home"), pl.col(f"w_{comp}").cast(pl.Float64).alias("w_home"))
    a = tg.select("game_id", pl.col("team").alias("away_team"), f(comp).alias("y_away"), pl.col(f"w_{comp}").cast(pl.Float64).alias("w_away"))
    return s.join(h, on=["game_id", "home_team"], how="left").join(a, on=["game_id", "away_team"], how="left").with_columns(pl.col("w_home").fill_null(1.0).clip(lower_bound=1.0), pl.col("w_away").fill_null(1.0).clip(lower_bound=1.0))


def to_native(x, comp: str, const: dict, var: bool = False):
    """Back-transform a filter output (mean, or variance with var=True) to the component's own units."""
    k = const[comp]["s"] / 9.0
    return x * k * k if var else const[comp]["m"] + (x - 22) * k
