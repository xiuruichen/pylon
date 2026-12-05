"""Model B: discriminative game models on point-in-time team features (ridge and regularised gradient boosting).

Targets are margin (home minus away) and total points; each gets a normal predictive distribution whose dispersion is the OUT-OF-FOLD residual
spread (folds are whole seasons, so the dispersion is not flattered by in-sample fit). Win probability is Phi(mu / sd). Two feature sets:
  market-free      football features only (matchup differences of EPA, success, sacks, turnovers; QB form; rest; weather; Elo)
  market-augmented the same plus the Vegas line, total and de-vigged win probability, to test whether football features add information the market lacks.
"""
import numpy as np
import polars as pl
from lightgbm import LGBMRegressor
from scipy.stats import norm
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nflml.backtest.team_games import METRICS, devig_home_prob

MATCHUP = [f"{s}_{m}" for m in METRICS + ["pts"] for s in ("hv", "av")]
TEAM = [f"{s}_{k}_{m}" for s in ("h", "a") for k in ("o", "x") for m in ("epa", "epa_pass", "epa_run", "sr")]
CONTEXT = ["rest_diff", "div_game", "indoors", "wind", "temp", "h_n_prior", "a_n_prior", "elo_diff"]
QB = ["h_qb_epa_prior", "a_qb_epa_prior", "h_qb_n_prior", "a_qb_n_prior", "h_qb_changed", "a_qb_changed"]
MARKET = ["spread_line", "total_line", "mkt_p_home"]
FREE = MATCHUP + TEAM + CONTEXT + QB


def design(df: pl.DataFrame, cols: list[str]) -> np.ndarray:
    d = df.with_columns(devig_home_prob(pl.col("home_moneyline"), pl.col("away_moneyline")).alias("mkt_p_home"))
    return d.select([pl.col(c).cast(pl.Float64) for c in cols]).to_numpy()


def _model(kind: str, alpha: float = 1000.0):
    if kind == "ridge":
        return make_pipeline(SimpleImputer(strategy="mean"), StandardScaler(), Ridge(alpha=alpha))
    return make_pipeline(SimpleImputer(strategy="mean"),
                         LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=4, min_child_samples=60, subsample=0.7, subsample_freq=1,
                                       colsample_bytree=0.6, reg_lambda=30.0, random_state=7, verbose=-1))


def _fit_dist(kind: str, X: np.ndarray, y: np.ndarray, groups: np.ndarray, alpha: float = 1000.0):
    """Fit on all training rows; dispersion from season-blocked out-of-fold residuals."""
    n_splits = min(5, len(np.unique(groups)))
    oof = np.empty_like(y)
    for tr, va in GroupKFold(n_splits=n_splits).split(X, y, groups):
        oof[va] = _model(kind, alpha).fit(X[tr], y[tr]).predict(X[va])
    return _model(kind, alpha).fit(X, y), float(np.std(y - oof))


def make_predictor(kind: str, market: bool, elo_by_game: pl.DataFrame, alpha: float = 1000.0):
    cols = FREE + (MARKET if market else [])

    def predict(train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
        tr = train.join(elo_by_game, on="game_id").filter(pl.col("season") >= 2014)
        te = test.join(elo_by_game, on="game_id", how="left")
        X, Xt = design(tr, cols), design(te, cols)
        g = tr["season"].to_numpy()
        mm, sm = _fit_dist(kind, X, tr["margin"].to_numpy().astype(float), g, alpha)
        mt, st = _fit_dist(kind, X, tr["total"].to_numpy().astype(float), g, alpha)
        mu_m, mu_t = mm.predict(Xt), mt.predict(Xt)
        return pl.DataFrame({"p_home": norm.cdf(mu_m / sm), "mu_margin": mu_m, "sd_margin": np.full(len(mu_m), sm), "mu_total": mu_t, "sd_total": np.full(len(mu_t), st)})
    return predict
