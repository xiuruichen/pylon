"""Share-level evaluation of the learned usage model vs the EWMA prior."""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.player_dataset import player_game_table
from nflml.backtest.rosters import build_rosters
from nflml.backtest.team_dataset import team_game_table
from nflml.config import settings
from nflml.models.usage import FEATURES, UsageModel
from nflml.tracking.provenance import stamp


def _score(d: pl.DataFrame, pred: str, label: str) -> dict:
    y, p = d[label].to_numpy(), d[pred].fill_null(0).to_numpy()
    g = d.with_columns(pl.col(pred).fill_null(0)).group_by("season", "week", "team").agg(
        pl.corr(pl.col(pred).rank(), pl.col(label).rank()).alias("rho"), pl.len().alias("n")).filter(pl.col("n") >= 4)
    return {"mae": float(np.abs(y - p).mean()), "spearman_within_team": float(g["rho"].drop_nans().drop_nulls().mean())}


def run_usage_eval(train_end: int = 2018, eval_seasons: list[int] | None = None) -> dict:
    eval_seasons = eval_seasons or [2019, 2020]
    tg, players = team_game_table(), player_game_table(3.0)
    ros = build_rosters(players, tg, sorted(set(range(2014, train_end + 1)) | set(eval_seasons)))
    um = UsageModel().fit(ros.filter(pl.col("season") <= train_end))
    ev = um.predict(ros.filter(pl.col("season").is_in(eval_seasons) & pl.col("played")))
    out = {**stamp(), "fit_through": train_end, "eval_seasons": eval_seasons}
    t = ev.filter(pl.col("position").is_in(["RB", "WR"])).drop_nulls("tgt_share")
    c = ev.drop_nulls("carry_share")
    out["targets"] = {"n": t.height, "ewma_prior": _score(t, "tgt_share_prior", "tgt_share"), "model": _score(t, "tgt_share_model", "tgt_share")}
    out["carries"] = {"n": c.height, "ewma_prior": _score(c, "carry_share_prior", "carry_share"), "model": _score(c, "carry_share_model", "carry_share")}
    for pos in ("RB", "WR"):
        tp = t.filter(pl.col("position") == pos)
        out[f"targets_{pos}"] = {"ewma_prior": _score(tp, "tgt_share_prior", "tgt_share"), "model": _score(tp, "tgt_share_model", "tgt_share")}
    imp = sorted(zip(FEATURES, um.tgt.feature_importances_), key=lambda x: -x[1])[:8]
    out["tgt_top_features"] = [(f, int(v)) for f, v in imp]
    d = settings.data_dir / "runs"
    (d / f"usage_eval_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float))
    return out
