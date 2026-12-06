"""Chunk 3: compare interval-band designs on the saved walk-forward residual table (protocol in docs/PLAN_V2.md). Exploratory: 2022-2026 were seen."""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.config import settings
from nflml.eval.conformal import aci
from nflml.models.stacker_v2 import POS, apply_bands, residual_quantiles
from nflml.tracking.provenance import stamp

LEVELS = {50: ("lo50", "hi50", 0.50), 80: ("lo80", "hi80", 0.80), 90: ("lo90", "hi90", 0.90), 95: ("lo95", "hi95", 0.95)}
TEST = (2024, 2025, 2026)


def _score(y, lo, hi, a):
    return float(np.mean((hi - lo) + (2 / a) * np.maximum(lo - y, 0) + (2 / a) * np.maximum(y - hi, 0)))


def _design_ab(res: pl.DataFrame, recent: int | None) -> pl.DataFrame:
    parts = []
    for s in TEST:
        pool = res.filter(pl.col("season") < s)
        if recent:
            pool = pool.filter(pl.col("season") >= s - recent)
        te = res.filter(pl.col("season") == s)
        parts.append(apply_bands(te, te["stack_v2"].to_numpy(), residual_quantiles(pool)))
    return pl.concat(parts)


def _design_c(res: pl.DataFrame) -> pl.DataFrame:
    """ACI on |resid| / sim_sd per position; the calibration scores for season s are all earlier seasons; the stream is season s in week order."""
    out = []
    z = {lvl: None for lvl in LEVELS}
    parts = {}
    for p in POS:
        g = res.filter(pl.col("position") == p).with_columns((pl.col("resid").abs() / pl.col("sim_sd").clip(lower_bound=0.5)).alias("sc"))
        for s in TEST:
            cal = g.filter(pl.col("season") < s)["sc"].to_numpy()
            te = g.filter(pl.col("season") == s).sort("week")
            y, mu, sd = te["resid"].to_numpy(), np.zeros(te.height), te["sim_sd"].clip(lower_bound=0.5).to_numpy()
            cols = {}
            for lvl, (lo, hi, cov) in LEVELS.items():
                r = aci(y, mu, sd, cal, alpha=1 - cov, gamma=0.01)
                cols[lo], cols[hi] = te["stack_v2"].to_numpy() + r["lo"], te["stack_v2"].to_numpy() + r["hi"]
            for k in ("lo95", "lo90", "lo80", "lo50"):
                cols[k] = np.clip(cols[k], 0.0, None)
            parts.setdefault(p, []).append(te.with_columns([pl.Series(k, v) for k, v in cols.items()]))
    for p in POS:
        out.extend(parts[p])
    return pl.concat(out)


def _report(b: pl.DataFrame) -> dict:
    y = b["ppr_points"].to_numpy() if "ppr_points" in b.columns else (b["resid"] + b["stack_v2"]).to_numpy()
    rep, gaps = {}, []
    for p in POS + ("all",):
        m = (b["position"] == p).to_numpy() if p != "all" else np.ones(b.height, bool)
        r = {}
        for lvl, (lo, hi, cov) in LEVELS.items():
            c = float(((y[m] >= b[lo].to_numpy()[m]) & (y[m] <= b[hi].to_numpy()[m])).mean())
            r[f"cov{lvl}"] = c
            if p != "all":
                gaps.append(abs(c - cov))
        r["interval_score90"] = _score(y[m], b["lo90"].to_numpy()[m], b["hi90"].to_numpy()[m], 0.10)
        r["width90"] = float((b["hi90"] - b["lo90"]).to_numpy()[m].mean())
        rep[p] = r
    rep["mean_abs_gap"] = float(np.mean(gaps))
    return rep


def run_bands() -> dict:
    res = pl.read_parquet(settings.data_dir / "predictions" / "conformal_residuals.parquet").filter(pl.col("season") >= 2022)
    designs = {"A_all_earlier": _design_ab(res, None), "B_last_two_seasons": _design_ab(res, 2), "C_aci_scaled": _design_c(res)}
    out = {**stamp(), "exploratory": True, "n": {k: v.height for k, v in designs.items()}, "designs": {k: _report(v) for k, v in designs.items()}}
    (settings.data_dir / "runs" / f"bands_eval_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
