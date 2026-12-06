"""Chunk 2: do history features improve P(active)? p-active-v2 vs v2 + history (protocol in docs/PLAN_V2.md). Exploratory."""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.active_eval import _prob_scores
from nflml.backtest.walkforward import FINAL
from nflml.config import settings
from nflml.models.active import FEATURES, HISTORY_FEATURES, ActiveModel, add_features, add_history
from nflml.tracking.provenance import stamp

TEST = [2022, 2023, 2024, 2025, 2026]


def run_hist() -> dict:
    ev = add_history(add_features(pl.read_parquet(FINAL).filter(pl.col("sim").is_not_null()), listed_from_row=True))
    parts = []
    for s in TEST:
        tr, te = ev.filter(pl.col("season") < s), ev.filter(pl.col("season") == s)
        parts.append(te.with_columns(pl.Series("p_v2", ActiveModel().fit(tr).predict(te)),
                                     pl.Series("p_v3", ActiveModel(FEATURES + HISTORY_FEATURES).fit(tr).predict(te))))
    d = pl.concat(parts)
    # ablation: v3 with one history feature removed at a time (which input carries the gain), and the oracle on the same rows
    for drop in HISTORY_FEATURES:
        feats = FEATURES + [f for f in HISTORY_FEATURES if f != drop]
        d = d.with_columns(pl.Series(f"p_wo_{drop}", np.concatenate([ActiveModel(feats).fit(ev.filter(pl.col("season") < s)).predict(ev.filter(pl.col("season") == s)) for s in TEST])))
    d = d.with_columns(pl.Series("p_hist_only", np.concatenate([ActiveModel(HISTORY_FEATURES + ["pos_code", "week"]).fit(ev.filter(pl.col("season") < s)).predict(ev.filter(pl.col("season") == s)) for s in TEST])))
    y = d["played"].cast(pl.Int32).to_numpy()
    keys = (d["season"].cast(pl.Utf8) + "-" + d["week"].cast(pl.Utf8)).to_numpy()
    ua = np.unique(keys)
    idx = {k: np.where(keys == k)[0] for k in ua}
    rng = np.random.default_rng(0)
    draws = [np.concatenate([idx[k] for k in rng.choice(ua, len(ua))]) for _ in range(1000)]
    pts, sim = d["ppr_actual"].to_numpy(), d["sim"].to_numpy()
    out = {**stamp(), "exploratory": True}
    for sub, mask in (("2024_2026", (d["season"] >= 2024).to_numpy()), ("2022_2026", np.ones(d.height, bool))):
        r = {}
        for n in ("p_v2", "p_v3"):
            p = np.clip(d[n].to_numpy(), 1e-4, 1 - 1e-4)
            r[n] = {**_prob_scores(y[mask], p[mask]), "uncond_mae": float(np.mean(np.abs(pts[mask] - p[mask] * sim[mask])))}
        b2, b3 = (np.clip(d["p_v2"].to_numpy(), 1e-4, 1 - 1e-4) - y) ** 2,(np.clip(d["p_v3"].to_numpy(), 1e-4, 1 - 1e-4) - y) ** 2
        da = (b3 - b2) * mask
        bs = [da[i].sum() / mask[i].sum() for i in draws]
        r["brier_v3_minus_v2"] = {"diff": float(da.sum() / mask.sum()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
        e2, e3 = np.abs(pts - d["p_v2"].to_numpy() * sim), np.abs(pts - d["p_v3"].to_numpy() * sim)
        dm = (e3 - e2) * mask
        ms = [dm[i].sum() / mask[i].sum() for i in draws]
        r["uncond_mae_v3_minus_v2"] = {"diff": float(dm.sum() / mask.sum()), "ci95": [float(np.percentile(ms, 2.5)), float(np.percentile(ms, 97.5))]}
        r["oracle_uncond_mae"] = float(np.mean(np.abs(pts[mask] - d["played"].cast(pl.Float64).to_numpy()[mask] * sim[mask])))
        r["ablation_drop_one"] = {n: {"brier": float(np.mean(((np.clip(d[c].to_numpy(), 1e-4, 1 - 1e-4) - y)[mask]) ** 2)),
                                      "uncond_mae": float(np.mean(np.abs(pts[mask] - d[c].to_numpy()[mask] * sim[mask])))}
                                  for n, c in [(f, f"p_wo_{f}") for f in HISTORY_FEATURES] + [("history_only_plus_pos_week", "p_hist_only")]}
        out[sub] = r
    (settings.data_dir / "runs" / f"active_hist_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
