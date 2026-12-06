"""Chunk 1b: recalibrate P(active) with a map fitted on the previous season's out-of-sample predictions only (protocol in docs/PLAN_V2.md).

Exploratory: 2022-2026 were seen. For test season s, the model trained on seasons < s-1 predicts season s-1; the calibrator is fitted on those
predictions and applied to the season-s predictions of the model trained on seasons < s. Nothing from season s reaches the calibrator.
"""
import json
from datetime import datetime

import numpy as np
import polars as pl
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from nflml.backtest.active_eval import _prob_scores
from nflml.backtest.walkforward import FINAL
from nflml.config import settings
from nflml.models.active import ActiveModel, add_features
from nflml.tracking.provenance import stamp

TEST = [2023, 2024, 2025, 2026]


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def _ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).sum() for b in range(bins) if (idx == b).any()) / len(p))


def run_recal() -> dict:
    ev = add_features(pl.read_parquet(FINAL).filter(pl.col("sim").is_not_null()), listed_from_row=True)
    parts = []
    for s in TEST:
        prev = ev.filter(pl.col("season") == s - 1)
        p_prev = ActiveModel().fit(ev.filter(pl.col("season") < s - 1)).predict(prev)
        y_prev = prev["played"].cast(pl.Int32).to_numpy()
        platt = LogisticRegression(C=1e6).fit(_logit(p_prev)[:, None], y_prev)
        iso = IsotonicRegression(y_min=1e-3, y_max=1 - 1e-3, out_of_bounds="clip").fit(p_prev, y_prev)
        te = ev.filter(pl.col("season") == s)
        p = ActiveModel().fit(ev.filter(pl.col("season") < s)).predict(te)
        parts.append(te.with_columns(pl.Series("p_raw", p), pl.Series("p_platt", platt.predict_proba(_logit(p)[:, None])[:, 1]), pl.Series("p_iso", iso.predict(p))))
    d = pl.concat(parts)
    out = {**stamp(), "exploratory": True}
    keys = (d["season"].cast(pl.Utf8) + "-" + d["week"].cast(pl.Utf8)).to_numpy()
    ua = np.unique(keys)
    idx = {k: np.where(keys == k)[0] for k in ua}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([idx[k] for k in rng.choice(ua, len(ua))]) for _ in range(1000)]
    for sub, mask in (("2024_2026", (d["season"] >= 2024).to_numpy()), ("2023_2026", np.ones(d.height, bool))):
        y = d["played"].cast(pl.Int32).to_numpy()
        pts, sim = d["ppr_actual"].to_numpy(), d["sim"].to_numpy()
        r = {}
        for n in ("p_raw", "p_platt", "p_iso"):
            p = np.clip(d[n].to_numpy(), 1e-4, 1 - 1e-4)
            r[n] = {**_prob_scores(y[mask], p[mask]), "ece": _ece(y[mask], p[mask]), "uncond_mae": float(np.mean(np.abs(pts[mask] - p[mask] * sim[mask])))}
        raw = (np.clip(d["p_raw"].to_numpy(), 1e-4, 1 - 1e-4) - y) ** 2
        for n in ("p_platt", "p_iso"):
            da = ((np.clip(d[n].to_numpy(), 1e-4, 1 - 1e-4) - y) ** 2 - raw) * mask
            m = mask.sum()
            bs = [da[i].sum() / mask[i].sum() for i in draws]
            r[f"brier_{n}_minus_raw"] = {"diff": float(da.sum() / m), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        out[sub] = r
    out["calibration_by_decile_2025_2026"] = {n: (d.filter(pl.col("season") >= 2025).with_columns(pl.col(n).qcut(10, allow_duplicates=True).alias("bin"))
                                                 .group_by("bin").agg(pl.col(n).mean().alias("pred"), pl.col("played").cast(pl.Float64).mean().alias("obs"))
                                                 .sort("pred").select("pred", "obs").to_dicts()) for n in ("p_raw", "p_platt", "p_iso")}
    (settings.data_dir / "runs" / f"active_recal_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
