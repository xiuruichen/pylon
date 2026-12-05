"""Walk-forward evaluation of game-result models against Elo and the Vegas closing line.

Protocol: for each test season s, every model is fit on played games of seasons < s only (features themselves are point-in-time) and predicts all of
season s. Splits: development 2018-2023, validation 2024, LOCKED 2025 (touched once, at the freeze, with allow_locked=True). Each model returns, per game,
a win probability and a normal predictive distribution for margin (home minus away) and total points, scored with proper rules (log loss, Brier,
CRPS) and compared with a game-clustered paired bootstrap. Vegas is the hard benchmark: win probability from de-vigged moneylines, margin = spread,
total = total line, with dispersions estimated on training seasons only.
"""
import json
from datetime import datetime
from typing import Callable

import numpy as np
import polars as pl
from scipy.stats import norm

from nflml.backtest.team_games import devig_home_prob, game_table
from nflml.config import settings
from nflml.models.elo import EloParams, run_elo, select_params
from nflml.tracking.provenance import stamp

FIRST_EVAL, DEV_LAST, VALIDATION, LOCKED = 2018, 2023, 2024, 2025
Predictor = Callable[[pl.DataFrame, pl.DataFrame], pl.DataFrame]   # (train, test) -> p_home, mu_margin, sd_margin, mu_total, sd_total


def played(g: pl.DataFrame) -> pl.DataFrame:
    return g.filter(pl.col("home_win").is_not_null())


def crps_normal(y: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    z = (y - mu) / sd
    return sd * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def game_losses(test: pl.DataFrame, pred: pl.DataFrame) -> dict[str, np.ndarray]:
    y, p = test["home_win"].to_numpy(), np.clip(pred["p_home"].to_numpy(), 1e-4, 1 - 1e-4)
    m, t = test["margin"].to_numpy().astype(float), test["total"].to_numpy().astype(float)
    return {
        "logloss": -(y * np.log(p) + (1 - y) * np.log(1 - p)), "brier": (p - y) ** 2,
        "margin_mae": np.abs(m - pred["mu_margin"].to_numpy()), "margin_crps": crps_normal(m, pred["mu_margin"].to_numpy(), pred["sd_margin"].to_numpy()),
        "total_mae": np.abs(t - pred["mu_total"].to_numpy()), "total_crps": crps_normal(t, pred["mu_total"].to_numpy(), pred["sd_total"].to_numpy()),
        "correct": ((p > .5) == (y > .5)).astype(float) * (y != .5),
    }


# ---------------------------------------------------------------- baselines
def home_edge(train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
    n = test.height
    return pl.DataFrame({"p_home": [float(train["home_win"].mean())] * n, "mu_margin": [float(train["margin"].mean())] * n,
                         "sd_margin": [float(train["margin"].std())] * n, "mu_total": [float(train["total"].mean())] * n, "sd_total": [float(train["total"].std())] * n})


def vegas(train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
    tr = train.drop_nulls(["spread_line", "total_line"])
    sd_m = float((tr["margin"] - tr["spread_line"]).std())
    sd_t = float((tr["total"] - tr["total_line"]).std())
    return test.select(devig_home_prob(pl.col("home_moneyline"), pl.col("away_moneyline")).alias("p_home"), pl.col("spread_line").alias("mu_margin"),
                       pl.lit(sd_m).alias("sd_margin"), pl.col("total_line").alias("mu_total"), pl.lit(sd_t).alias("sd_total"))


def elo_predictor(all_games: pl.DataFrame, params: EloParams) -> Predictor:
    e = run_elo(all_games, params)

    def predict(train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
        j = train.join(e, on="game_id")
        sd_m = float((j["margin"] - j["elo_margin"]).std())
        mu_t = float(train["total"].mean())
        sd_t = float(train["total"].std())
        t = test.join(e, on="game_id", how="left")
        return t.select(pl.col("elo_p_home").alias("p_home"), pl.col("elo_margin").alias("mu_margin"), pl.lit(sd_m).alias("sd_margin"),
                        pl.lit(mu_t).alias("mu_total"), pl.lit(sd_t).alias("sd_total"))
    return predict


def baselines(g: pl.DataFrame) -> dict[str, Predictor]:
    prm = select_params(g, upto=2017)    # hyperparameters from seasons before the first test season
    return {"home_edge": home_edge, "elo": elo_predictor(g, prm), "vegas": vegas}


# ---------------------------------------------------------------- harness
def walk_forward(models: dict[str, Predictor], g: pl.DataFrame | None = None, seasons: list[int] | None = None, allow_locked: bool = False) -> dict:
    g = g if g is not None else game_table()
    seasons = seasons or list(range(FIRST_EVAL, VALIDATION + 1))
    if max(seasons) >= LOCKED and not allow_locked:
        raise RuntimeError(f"season {max(seasons)} is locked (from {LOCKED}); pass allow_locked=True only at the pre-registered freeze")
    pl_ = played(g).drop_nulls(["spread_line", "total_line", "home_moneyline", "away_moneyline"])
    rows = {name: {k: [] for k in ("logloss", "brier", "margin_mae", "margin_crps", "total_mae", "total_crps", "correct")} for name in models}
    meta = []
    for s in seasons:
        train, test = pl_.filter(pl.col("season") < s), pl_.filter(pl.col("season") == s)
        meta.append(test.select("game_id", "season", "week"))
        for name, fn in models.items():
            loss = game_losses(test, fn(train, test))
            for k, v in loss.items():
                rows[name][k].append(v)
    cat = {n: {k: np.concatenate(v) for k, v in d.items()} for n, d in rows.items()}
    ids = pl.concat(meta)
    return {"seasons": seasons, "n_games": ids.height, "losses": cat, "meta": ids}


def summarize(res: dict, ref: str = "vegas", boot: int = 2000, seed: int = 0) -> dict:
    cat, n = res["losses"], res["n_games"]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(boot, n))
    out = {"seasons": res["seasons"], "n_games": n, "reference": ref, "models": {}}
    for name, d in cat.items():
        m = {k: float(v.mean()) for k, v in d.items() if k != "correct"}
        m["accuracy"] = float(d["correct"].mean())    # ties count as wrong for every model alike (about 0.2% of games)
        diffs = {}
        if name != ref:
            for k in ("logloss", "brier", "margin_crps", "total_crps", "margin_mae", "total_mae"):
                dd = d[k] - cat[ref][k]
                bs = dd[idx].mean(1)
                diffs[k] = [float(dd.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
        out["models"][name] = {"metrics": m, "vs_" + ref: diffs}
    return out


def all_models(g: pl.DataFrame) -> dict[str, Predictor]:
    from nflml.models.game_gbm import make_predictor

    base = baselines(g)
    prm = select_params(g, upto=2017)
    elo = run_elo(g, prm).select("game_id", "elo_diff")     # pre-game Elo difference is point-in-time by construction
    models = dict(base)
    for kind in ("ridge", "gbm"):
        models[f"{kind}_free"] = make_predictor(kind, False, elo)
        models[f"{kind}_market"] = make_predictor(kind, True, elo)
    return models


def run(seasons: list[int] | None = None, allow_locked: bool = False, tag: str = "baselines", full: bool = False) -> dict:
    g = game_table()
    res = walk_forward(all_models(g) if full else baselines(g), g, seasons, allow_locked)
    out = {**stamp(), **summarize(res)}
    (settings.data_dir / "runs").mkdir(parents=True, exist_ok=True)
    (settings.data_dir / "runs" / f"games_eval_{tag}_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
