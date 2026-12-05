"""Team-level backtest of the Stage 1 game-script simulator vs naive marginals."""
import json
from datetime import datetime, timezone

import numpy as np
import polars as pl

from nflml.backtest.team_dataset import team_game_table
from nflml.config import settings
from nflml.tracking.provenance import stamp
from nflml.eval.calibration import coverage, crps_empirical, randomized_pit
from nflml.models.sim.stage1_script import fit_stage1, games_wide, simulate_games

TRAIN_END = 2020          # fit on 2013..2020
VALIDATION = [2021]
N_SIMS = 2000
TARGETS = ["pts", "plays", "dropbacks", "tds"]


def _score(sims: np.ndarray, y: np.ndarray, rng) -> dict:
    pit = randomized_pit(sims, y, rng)
    return {"crps": float(crps_empirical(sims, y).mean()), "cov50": coverage(pit, 0.5),
            "cov80": coverage(pit, 0.8), "cov95": coverage(pit, 0.95),
            "pit_hist": np.histogram(pit, bins=10, range=(0, 1))[0].tolist(), "bias": float((sims.mean(0) - y).mean())}


def run_stage1(seasons: list[int] | None = None, n_sims: int = N_SIMS, seed: int = 7) -> dict:
    seasons = seasons or VALIDATION
    tg = team_game_table()
    train = tg.filter((pl.col("season") >= 2013) & (pl.col("season") <= TRAIN_END))
    params = fit_stage1(train)
    games = games_wide(tg.filter(pl.col("season").is_in(seasons)))
    rng = np.random.default_rng(seed)
    sim = simulate_games(params, games, n_sims, rng)

    res: dict = {"params": {"alpha": params.alpha, "r_pts": params.r_pts, "rho": params.rho,
                            "r_plays": params.r_plays, "tau_share": params.tau_share,
                            "plays_coef": params.plays_coef.tolist(), "share_coef": params.share_coef.tolist()},
                 "n_games": games.height, "seasons": seasons, "targets": {}}
    for t in TARGETS:
        sims = np.concatenate([sim["h"][t], sim["a"][t]], axis=1)
        y = np.concatenate([games[f"h_{t}"].to_numpy(), games[f"a_{t}"].to_numpy()]).astype(float)
        res["targets"][t] = _score(sims, y, rng)

    # naive baseline for points: NB around implied points with the SAME marginal but no copula/script
    # (marginal CRPS is identical by construction; the gain from the simulator is the JOINT structure)
    # Joint check: does the simulated game script reproduce realized correlations?
    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])
    margin_h = games["h_pts"].to_numpy() - games["a_pts"].to_numpy()
    real = {
        "corr_margin_dropbackshare": corr(np.r_[margin_h, -margin_h],
                                          np.r_[games["h_dropbacks"].to_numpy() / games["h_plays"].to_numpy(),
                                                games["a_dropbacks"].to_numpy() / games["a_plays"].to_numpy()]),
        "corr_pts_dropbacks": corr(np.r_[games["h_pts"].to_numpy(), games["a_pts"].to_numpy()],
                                   np.r_[games["h_dropbacks"].to_numpy(), games["a_dropbacks"].to_numpy()]),
        "corr_home_away_pts": corr(games["h_pts"].to_numpy(), games["a_pts"].to_numpy()),
    }
    ph, pa_ = sim["h"], sim["a"]
    sm = ph["pts"] - pa_["pts"]
    simc = {
        "corr_margin_dropbackshare": corr(np.r_[sm.ravel(), -sm.ravel()],
                                          np.r_[(ph["dropbacks"] / ph["plays"]).ravel(), (pa_["dropbacks"] / pa_["plays"]).ravel()]),
        "corr_pts_dropbacks": corr(np.r_[ph["pts"].ravel(), pa_["pts"].ravel()],
                                   np.r_[ph["dropbacks"].ravel(), pa_["dropbacks"].ravel()]),
        "corr_home_away_pts": corr(ph["pts"].ravel(), pa_["pts"].ravel()),
    }
    res["joint_corr"] = {"realized": real, "simulated": simc}
    res["vegas_anchor"] = {
        "sim_mean_margin_minus_spread": float((sm.mean(0) - games["spread"].to_numpy()).mean()),
        "sim_mean_total_minus_line": float(((ph["pts"] + pa_["pts"]).mean(0) - games["total_line"].to_numpy()).mean()),
    }
    res.update(stamp())
    res["run_at"] = datetime.now(timezone.utc).isoformat()
    out = settings.data_dir / "runs"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"stage1_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(res, indent=2))
    return res
