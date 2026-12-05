"""Walk-forward evaluation of P(active) and of UNCONDITIONAL expected points (0 when inactive), on the T1 table.

Test seasons 2022-2026 (each predicted from earlier seasons only). Exploratory: these seasons were already seen.
"""
import json
from datetime import datetime

import numpy as np
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score

from nflml.backtest.walkforward import FINAL
from nflml.config import settings
from nflml.eval.metrics import mae, mean_spearman, paired_bootstrap_mae, rmse
from nflml.models.active import ActiveModel, add_features
from nflml.tracking.provenance import stamp

TEST_SEASONS = [2022, 2023, 2024, 2025, 2026]


def _prob_scores(y: np.ndarray, p: np.ndarray) -> dict:
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return {"brier": float(np.mean((p - y) ** 2)), "logloss": float(log_loss(y, p)), "auc": float(roc_auc_score(y, p)), "mean_p": float(p.mean())}


def run_active_eval() -> dict:
    ev = add_features(pl.read_parquet(FINAL)).filter(pl.col("sim").is_not_null())
    parts = []
    for s in TEST_SEASONS:
        tr, te = ev.filter(pl.col("season") < s), ev.filter(pl.col("season") == s)
        m = ActiveModel().fit(tr)
        parts.append(te.with_columns(pl.Series("p_model", m.predict(te)), pl.Series("p_platt", m.predict_baseline_platt(te))))
    d = pl.concat(parts)
    y = d["played"].cast(pl.Int32).to_numpy()
    out = {**stamp(), "exploratory": True, "n_rows": d.height, "play_rate": float(y.mean()), "report_late_frac": float(d["report_late"].mean()),
           "listed_frac": float(d["listed"].mean()),
           "probabilities": {k: _prob_scores(y, d[c].to_numpy()) for k, c in [("appearance_rate", "p_active"), ("platt_rate", "p_platt"), ("model", "p_model")]}}
    # where does the signal come from? same walk-forward with feature groups removed
    from nflml.models.active import ECR_FEATURES, FEATURES, INJURY_FEATURES

    variants = {"no_injury_report": [f for f in FEATURES if f not in INJURY_FEATURES],
                "no_consensus_rank": [f for f in FEATURES if f not in ECR_FEATURES],
                "neither": [f for f in FEATURES if f not in INJURY_FEATURES + ECR_FEATURES]}
    abl = {}
    for name, feats in variants.items():
        pp = []
        for s in TEST_SEASONS:
            tr, te = ev.filter(pl.col("season") < s), ev.filter(pl.col("season") == s)
            pp.append(ActiveModel(feats).fit(tr).predict(te))
        abl[name] = _prob_scores(y, np.concatenate(pp))
    out["ablation"] = abl
    # calibration table by model-probability decile
    q = d.with_columns(pl.col("p_model").qcut(10, allow_duplicates=True).alias("bin")).group_by("bin").agg(
        pl.col("p_model").mean().alias("pred"), pl.col("played").cast(pl.Float64).mean().alias("obs"), pl.len().alias("n")).sort("pred")
    out["calibration_model"] = q.select("pred", "obs", "n").to_dicts()
    q2 = d.with_columns(pl.col("p_active").qcut(10, allow_duplicates=True).alias("bin")).group_by("bin").agg(
        pl.col("p_active").mean().alias("pred"), pl.col("played").cast(pl.Float64).mean().alias("obs"), pl.len().alias("n")).sort("pred")
    out["calibration_appearance_rate"] = q2.select("pred", "obs", "n").to_dicts()
    # unconditional expected points: P(play) x simulated points-if-plays, vs actual points (0 when inactive)
    d = d.with_columns((pl.col("p_active") * pl.col("sim")).alias("e_rate"), (pl.col("p_platt") * pl.col("sim")).alias("e_platt"),
                       (pl.col("p_model") * pl.col("sim")).alias("e_model"), (pl.col("played").cast(pl.Float64) * pl.col("sim")).alias("e_oracle"),
                       pl.col("ppr_actual").alias("ppr_points"))
    y2 = d["ppr_points"].to_numpy()
    cols = ["e_rate", "e_platt", "e_model", "e_oracle"]
    out["unconditional_points"] = {c: {"mae": mae(y2, d[c].to_numpy()), "rmse": rmse(y2, d[c].to_numpy()), "spearman": mean_spearman(d, c)} for c in cols}
    out["unconditional_mae_diff_ci95"] = {f"{a}_minus_{b}": paired_bootstrap_mae(d, a, b) for a, b in
                                          [("e_model", "e_rate"), ("e_model", "e_platt"), ("e_platt", "e_rate")]}
    out["by_season_brier"] = {int(s): {"rate": float(np.mean((g["p_active"].to_numpy() - g["played"].cast(pl.Int32).to_numpy()) ** 2)),
                                       "model": float(np.mean((g["p_model"].to_numpy() - g["played"].cast(pl.Int32).to_numpy()) ** 2))}
                              for (s,), g in d.group_by("season")}
    p = settings.data_dir / "predictions" / "p_active_walkforward.parquet"
    d.select("season", "week", "team", "player_id", "p_active", "p_platt", "p_model", "played").write_parquet(p)
    (settings.data_dir / "runs" / f"active_eval_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
