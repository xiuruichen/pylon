"""P(active): probability a rostered QB/RB/WR plays (offense snaps > 0), from pre-gameday information only.

Features: recent appearance rate, the final injury-report status and practice participation (dropped if the report is stamped on or
after gameday), role (usage priors), recent form, position, game context, and whether consensus ranks him (experts already price
injuries in). Walk-forward: test season s is predicted from seasons < s only.
"""
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from nflml.backtest.dataset import _raw

REPORT = {"Out": 4, "Doubtful": 3, "Questionable": 2, "Probable": 1}
PRACTICE = {"Full Participation in Practice": 1, "Limited Participation in Practice": 2,
            "Did Not Participate In Practice": 3, "Out (Definitely Will Not Play)": 4}
FEATURES = ["p_active", "report_code", "practice_code", "listed", "tgt_share_prior", "carry_share_prior", "l0", "pos_code",
            "implied_pts", "team_spread", "ecr_missing", "ecr_rank", "week"]


def injury_table() -> pl.DataFrame:
    """One row per (season, week, player): last report + practice status and the DATE the report was last modified."""
    i = _raw("injuries").filter(pl.col("game_type") == "REG")
    return i.select(
        pl.col("season").cast(pl.Int32), pl.col("week").cast(pl.Int32), pl.col("gsis_id").alias("player_id"),
        pl.col("report_status").replace_strict(REPORT, default=0, return_dtype=pl.Int32).alias("report_code"),
        pl.col("practice_status").replace_strict(PRACTICE, default=0, return_dtype=pl.Int32).alias("practice_code"),
        pl.col("date_modified").dt.date().alias("report_date"),
    ).unique(["season", "week", "player_id"], keep="last")


def add_features(ev: pl.DataFrame, listed_from_row: bool = False) -> pl.DataFrame:
    """listed_from_row=True (p-active-v2): `listed` means a report row exists for the player-week, in every season.
    The default keeps the original definition, which needs `date_modified` and is false for all of 2025-2026."""
    inj = injury_table().with_columns(pl.lit(True).alias("_has_row"))
    d = ev.join(inj, on=["season", "week", "player_id"], how="left")
    # leakage guard: a report stamped on/after gameday is treated as unknown
    late = pl.col("report_date").is_not_null() & (pl.col("report_date") >= pl.col("gameday"))
    listed = (pl.col("_has_row").fill_null(False) & ~late) if listed_from_row else (pl.col("report_date").is_not_null() & ~late)
    d = d.with_columns(
        pl.when(late).then(None).otherwise(pl.col("report_code")).alias("report_code"),
        pl.when(late).then(None).otherwise(pl.col("practice_code")).alias("practice_code"),
        listed.alias("listed"),
        late.alias("report_late"),
        pl.col("position").replace_strict({"QB": 0, "RB": 1, "WR": 2}, default=-1).alias("pos_code"),
        pl.col("ecr_rank").is_null().alias("ecr_missing"),
    )
    return d.with_columns(pl.col("report_code").fill_null(0), pl.col("practice_code").fill_null(0)).drop("_has_row")


INJURY_FEATURES = ["report_code", "practice_code", "listed"]
ECR_FEATURES = ["ecr_missing", "ecr_rank"]


def _X(d: pl.DataFrame, feats: list[str] | None = None) -> np.ndarray:
    return np.column_stack([d[c].cast(pl.Float64).to_numpy() for c in (feats or FEATURES)])


class ActiveModel:
    def __init__(self, features: list[str] | None = None) -> None:
        self.features = features or FEATURES
        self.gbm = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=8, min_child_samples=100, subsample=0.8,
                                      subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, verbose=-1, random_state=0)
        self.platt = LogisticRegression(C=1e6)

    def fit(self, d: pl.DataFrame) -> "ActiveModel":
        y = d["played"].cast(pl.Int32).to_numpy()
        self.gbm.fit(_X(d, self.features), y)
        p = np.clip(d["p_active"].to_numpy(), 1e-3, 1 - 1e-3)
        self.platt.fit(np.log(p / (1 - p))[:, None], y)  # stronger baseline: the appearance rate, recalibrated
        return self

    def predict(self, d: pl.DataFrame) -> np.ndarray:
        return self.gbm.predict_proba(_X(d, self.features))[:, 1]

    def predict_baseline_platt(self, d: pl.DataFrame) -> np.ndarray:
        p = np.clip(d["p_active"].to_numpy(), 1e-3, 1 - 1e-3)
        return self.platt.predict_proba(np.log(p / (1 - p))[:, None])[:, 1]


HISTORY_FEATURES = ["report_streak", "prev_report_code", "missed_last", "missed_l4"]


def add_history(d: pl.DataFrame) -> pl.DataFrame:
    """p-active-v3 candidates, built only from strictly earlier weeks: how long he has been on the injury report, his last designation, recent misses.
    Needs `played` for earlier rows only; a row's own `played` never enters its own features."""
    inj = injury_table().filter(pl.col("report_code") + pl.col("practice_code") > 0)
    code = {(s, w, p): rc for s, w, p, rc in inj.select("season", "week", "player_id", "report_code").iter_rows()}
    streak, prev = [], []
    for s, w, p in d.select("season", "week", "player_id").iter_rows():
        k = 0
        while (s, w - 1 - k, p) in code and w - 1 - k >= 1:
            k += 1
        streak.append(k)
        pc = 0
        for back in (1, 2, 3):
            if (s, w - back, p) in code:
                pc = code[(s, w - back, p)]
                break
        prev.append(pc)
    d = d.with_columns(pl.Series("report_streak", streak, dtype=pl.Int32), pl.Series("prev_report_code", prev, dtype=pl.Int32))
    # One row per player-week first: the table can hold the same player-week on two teams (stale rosters after a trade), and a shift over raw rows
    # would then read the same week's outcome. A player-week counts as played if he played for any team. No earlier week -> null, never 0.
    pw = (d.group_by("player_id", "season", "week").agg(pl.col("played").any().alias("_pl")).sort("player_id", "season", "week")
          .with_columns((~pl.col("_pl")).cast(pl.Int32).alias("_miss")))
    lags = [pl.col("_miss").shift(i).over("player_id") for i in range(1, 5)]
    pw = pw.with_columns(lags[0].alias("missed_last"),
                         pl.when(pl.all_horizontal(x.is_null() for x in lags)).then(None).otherwise(pl.sum_horizontal(lags)).alias("missed_l4")).select(
        "player_id", "season", "week", "missed_last", "missed_l4")
    return d.join(pw, on=["player_id", "season", "week"], how="left")
