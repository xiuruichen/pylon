"""Game predictors from the dynamic Bayesian rating filter, in the interface of the games harness (train, test) -> p_home, mu/sd margin and total.

For a test season s the hyperparameters are fitted on seasons before s only, then the filter runs through season s with its results arriving week by week, so each game's
prediction uses only earlier results (proved by tests/unit/test_bayes_ratings.py). No market input is used.
"""
import json
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm

from nflml.backtest.team_games import schedule_rows


def bayes_points_predictor(sched: pl.DataFrame | None = None, n_draws: int = 40, hyper_draws: int = 200, scale: float = 1.0, cache: dict | None = None,
                           cache_dir: Path | None = None, variant: str = "dynamic", obs: pl.DataFrame | None = None):
    """One-component filter. Default component: points. `obs` supplies another component as rows (season, week, game_id, home_team, away_team, y_home, y_away and
    optional w_home, w_away; see backtest/components.py). `scale` widens or narrows the predictive sd (1.0 = as the model states it)."""
    from nflml.models import bayes_ratings as br

    if obs is not None:
        s_all = obs.with_columns(pl.col("y_home").alias("home_score"), pl.col("y_away").alias("away_score"))
    else:
        s_all = schedule_rows(sched)
    wcols = [c for c in ("w_home", "w_away") if c in s_all.columns]
    teams = sorted(set(s_all["home_team"].to_list()) | set(s_all["away_team"].to_list()))
    store = cache if cache is not None else {}

    def games_up_to(last: int, observed_through: int) -> pl.DataFrame:
        s = s_all.filter(pl.col("season") <= last)
        hide = pl.col("season") > observed_through
        return s.select("season", "week", "game_id", "home_team", "away_team",
                        pl.when(hide).then(None).otherwise(pl.col("home_score")).alias("y_home"), pl.when(hide).then(None).otherwise(pl.col("away_score")).alias("y_away"), *wcols)

    def compute(s: int) -> dict:
        """Fit and predict one season, cached on disk (cache_dir) so seasons can run in separate processes and survive a crash."""
        files = (cache_dir / f"games_{s}.parquet", cache_dir / f"hyper_{s}.json", cache_dir / f"ratings_{s}.npz") if cache_dir else None
        if files and all(f.exists() for f in files):
            h = json.loads(files[1].read_text())
            return {"games": pl.read_parquet(files[0]), "draws": {k: np.asarray(v) for k, v in h["draws"].items()} | {"_diag": h["diag"]}}
        fit_panel = br.build_panel(games_up_to(s - 1, s - 1), teams)
        draws = br.fit_laplace(fit_panel, n_draws=hyper_draws, seed=s, variant=variant)
        out = br.predict(br.build_panel(games_up_to(s, s), teams), draws, n_draws=n_draws, variant=variant)
        if files:
            cache_dir.mkdir(parents=True, exist_ok=True)
            out["games"].write_parquet(files[0])
            # per-step pre-game state (mean and variance of mu, offense, defense), for sampling team ratings in the game simulator
            np.savez_compressed(files[2], mean=out["ratings"], var=out["rating_var"], teams=np.array(out["teams"]), keys=np.array(out["keys"]))
            files[1].write_text(json.dumps({"draws": {k: v[:50].tolist() for k, v in draws.items() if not k.startswith("_")},
                                            "diag": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in draws["_diag"].items()}}))
        import jax
        jax.clear_caches()
        return {"games": out["games"], "draws": draws}

    def predict(train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
        s = int(test["season"].max())
        if s not in store:
            store[s] = compute(s)
        gm = store[s]["games"]
        t = test.select("game_id").join(gm, on="game_id", how="left")
        sd_m, sd_t = np.sqrt(t["var_margin"].to_numpy()) * scale, np.sqrt(t["var_total"].to_numpy()) * scale
        mu = t["mu_margin"].to_numpy()
        return pl.DataFrame({"p_home": norm.cdf(mu / sd_m), "mu_margin": mu, "sd_margin": sd_m, "mu_total": t["mu_total"].to_numpy(), "sd_total": sd_t})
    predict.store = store
    predict.compute = compute
    return predict
