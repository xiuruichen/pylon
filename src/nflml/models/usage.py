"""Learned pre-game usage model: predicts a rostered player's share of team targets/carries IF he plays."""
import lightgbm as lgb
import numpy as np
import polars as pl

FEATURES = [
    "tgt_share_prior", "tgt_share_h15_prior", "tgt_share_h8_prior", "carry_share_prior", "carry_share_h15_prior",
    "carry_share_h8_prior", "tgt_pg_prior", "car_pg_prior", "snap_prior", "p_active", "n_app", "pos_code",
    "tgt_rank", "car_rank", "tgt_share_rel", "car_share_rel", "spread", "total_line", "implied_pts",
]
PARAMS = dict(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=60, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, random_state=0)


class UsageModel:
    def __init__(self, features: list[str] | None = None) -> None:
        self.features = features or FEATURES
        self.tgt = lgb.LGBMRegressor(**PARAMS)
        self.car = lgb.LGBMRegressor(**PARAMS)

    def fit(self, rosters: pl.DataFrame) -> "UsageModel":
        d = rosters.filter(pl.col("played"))
        t = d.filter(pl.col("position").is_in(["RB", "WR"])).drop_nulls("tgt_share")
        c = d.drop_nulls("carry_share")
        self.tgt.fit(t.select(self.features).to_numpy(), t["tgt_share"].to_numpy())
        self.car.fit(c.select(self.features).to_numpy(), c["carry_share"].to_numpy())
        return self

    def predict(self, rosters: pl.DataFrame) -> pl.DataFrame:
        X = rosters.select(self.features).to_numpy()
        tgt = np.clip(self.tgt.predict(X), 0, None)
        car = np.clip(self.car.predict(X), 0, None)
        tgt = np.where(rosters["position"].to_numpy() == "QB", 0.0, tgt)
        return rosters.with_columns(pl.Series("tgt_share_model", tgt), pl.Series("carry_share_model", car))
