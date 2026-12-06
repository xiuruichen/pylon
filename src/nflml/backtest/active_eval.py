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


def run_listed_compare() -> dict:
    """p-active-v2 protocol (docs/PLAN_V2.md): same model and walk-forward, only the definition of `listed` differs.
    A = from date_modified (false for 2025-2026). B = a report row exists. Exploratory."""
    base = pl.read_parquet(FINAL).filter(pl.col("sim").is_not_null())
    res, parts = {}, {}
    for name, flag in (("A_date_modified", False), ("B_row_present", True)):
        ev = add_features(base, listed_from_row=flag)
        ps = []
        for s in TEST_SEASONS:
            tr, te = ev.filter(pl.col("season") < s), ev.filter(pl.col("season") == s)
            ps.append(te.with_columns(pl.Series("p", ActiveModel().fit(tr).predict(te)), pl.lit(float(te["listed"].mean())).alias("listed_frac_s")))
        parts[name] = pl.concat(ps)
    a, b = parts["A_date_modified"], parts["B_row_present"]
    y = a["played"].cast(pl.Int32).to_numpy()
    for sub, mask in (("all_2022_2026", np.ones(a.height, bool)), ("2025_2026", (a["season"] >= 2025).to_numpy())):
        r = {n: _prob_scores(y[mask], d["p"].to_numpy()[mask]) for n, d in parts.items()}
        rng = np.random.default_rng(0)
        keys = (a["season"].cast(pl.Utf8) + "-" + a["week"].cast(pl.Utf8)).to_numpy()[mask]
        ua = np.unique(keys)
        pa, pb, yy = np.clip(a["p"].to_numpy()[mask], 1e-4, 1 - 1e-4), np.clip(b["p"].to_numpy()[mask], 1e-4, 1 - 1e-4), y[mask]
        da = (pb - yy) ** 2 - (pa - yy) ** 2
        idx = {k: np.where(keys == k)[0] for k in ua}
        boots = [da[np.concatenate([idx[k] for k in rng.choice(ua, len(ua))])].mean() for _ in range(1000)]
        r["brier_B_minus_A"] = {"diff": float(da.mean()), "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]}
        # unconditional expected points
        pts = a["ppr_actual"].to_numpy()[mask]
        sim = a["sim"].to_numpy()[mask]
        r["uncond_mae"] = {"A": float(np.mean(np.abs(pts - pa * sim))), "B": float(np.mean(np.abs(pts - pb * sim)))}
        res[sub] = r
    res["listed_frac"] = {n: {int(s): float(g["listed"].mean()) for (s,), g in d.group_by("season")} for n, d in parts.items()}
    res["calibration_B_2025_2026"] = (parts["B_row_present"].filter(pl.col("season") >= 2025).with_columns(pl.col("p").qcut(10, allow_duplicates=True).alias("bin"))
                                      .group_by("bin").agg(pl.col("p").mean().alias("pred"), pl.col("played").cast(pl.Float64).mean().alias("obs"), pl.len().alias("n")).sort("pred").select("pred", "obs", "n").to_dicts())
    (settings.data_dir / "runs" / f"active_listed_compare_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps({**stamp(), "exploratory": True, **res}, indent=2, default=float), encoding="utf-8")
    return res
