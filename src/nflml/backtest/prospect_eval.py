"""Walk-forward evaluation of the prospect model (draft classes 2008-2025) and historical comps.

Pre-specified hypothesis (written before any result): athletic testing (M3) and everything (M4) reduce out-of-sample RMSE for
rookie-year PPR versus draft capital alone (M1). Test classes are predicted only from earlier classes. Bootstrap by draft class.
"""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.config import ROOT, settings
from nflml.data.prospects import prospect_table
from nflml.models.prospect import ATH, CAP, SETS, Ridge, walk_forward
from nflml.tracking.provenance import stamp

MODELS = ["M0_mean", *SETS]


def _rmse(d: pl.DataFrame, k: str) -> float:
    return float(np.sqrt(((d["y1"] - d[k]) ** 2).mean()))


def _spearman(d: pl.DataFrame, k: str) -> float:
    return float(d.select(pl.corr(pl.col(k).rank(), pl.col("y1").rank())).item())


def class_bootstrap_delta(d: pl.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """RMSE(a) - RMSE(b), resampling whole draft classes. Negative means a is better."""
    g = d.group_by("cls").agg(((pl.col("y1") - pl.col(a)) ** 2).sum().alias("sa"), ((pl.col("y1") - pl.col(b)) ** 2).sum().alias("sb"), pl.len().alias("n"))
    sa, sb, n = (g[c].to_numpy() for c in ("sa", "sb", "n"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), (n_boot, len(n)))
    boots = np.sqrt(sa[idx].sum(1) / n[idx].sum(1)) - np.sqrt(sb[idx].sum(1) / n[idx].sum(1))
    return float(np.sqrt(sa.sum() / n.sum()) - np.sqrt(sb.sum() / n.sum())), float(np.quantile(boots, .025)), float(np.quantile(boots, .975))


def _block(d: pl.DataFrame) -> dict:
    out = {"n": d.height, "rmse": {k: _rmse(d, k) for k in MODELS}, "spearman": {k: _spearman(d, k) for k in MODELS}}
    out["delta_rmse_ci95"] = {f"{a}_minus_{b}": class_bootstrap_delta(d, a, b) for a, b in
                              [("M3_capital_athletic", "M1_capital"), ("M4_full", "M1_capital"), ("M2_capital_body", "M1_capital"), ("M1_capital", "M0_mean")]}
    return out


def alpha_sensitivity(t: pl.DataFrame) -> dict:
    """Is the null result an artifact of one regularization strength? Same walk-forward, different ridge alpha."""
    import nflml.models.prospect as pm

    res = {}
    for a in (2.0, 20.0, 200.0, 2000.0):
        pm.ALPHA = a
        old = pm.Ridge.__init__.__defaults__
        pm.Ridge.__init__.__defaults__ = (a,)
        w = walk_forward(t).drop_nulls(["M1_capital", "M3_capital_athletic"])
        res[str(a)] = {"M1": _rmse(w, "M1_capital"), "M3": _rmse(w, "M3_capital_athletic"), "M4": _rmse(w, "M4_full")}
        pm.Ridge.__init__.__defaults__ = old
    pm.ALPHA = 20.0
    return res


COMP_COLS = ["log_pick", "age", "ht_in", "wt", "forty", "vertical", "broad_jump", "cone", "shuttle"]
COMP_W = np.array([2.0, 1.0, 1.0, 1.0, 1.0, 0.7, 0.7, 0.5, 0.5])


def comps(t: pl.DataFrame, k: int = 5) -> list[dict]:
    """Nearest historical prospects (strictly earlier draft classes) in a position-specific standardized space."""
    rows = []
    for pos in ("QB", "RB", "WR"):
        d = t.filter(pl.col("position") == pos)
        X = np.column_stack([d[c].cast(pl.Float64).to_numpy() for c in COMP_COLS])
        med = np.nanmedian(X, axis=0)
        X = np.where(np.isnan(X), med, X)
        Z = (X - X.mean(0)) / (X.std(0) + 1e-9) * COMP_W
        u, s, vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
        xy = (Z - Z.mean(0)) @ vt[:2].T
        cls, pick = d["cls"].to_numpy(), d["pick"].to_numpy()
        names, y1, y2 = d["name"].to_list(), d["y1"].to_list(), d["y2"].to_list()
        for i in range(d.height):
            earlier = np.where(cls < cls[i])[0]
            if earlier.size == 0:
                nn = []
            else:
                dist = np.linalg.norm(Z[earlier] - Z[i], axis=1)
                nn = [{"name": names[j], "cls": int(cls[j]), "pick": int(pick[j]), "y1": y1[j], "y2": y2[j], "dist": round(float(dist[m]), 2)}
                      for m, j in zip(np.argsort(dist)[:k], earlier[np.argsort(dist)[:k]])]
            rows.append({"name": names[i], "cls": int(cls[i]), "pos": pos, "pick": int(pick[i]), "y1": y1[i], "y2": y2[i],
                         "x": round(float(xy[i, 0]), 3), "y": round(float(xy[i, 1]), 3), "comps": nn})
    return rows


def run_prospect_eval() -> dict:
    t = prospect_table()
    w = walk_forward(t)
    athletic_present = t.filter(pl.col("cls") <= 2025)
    out = {**stamp(), "hypothesis": "athletic testing adds predictive value for rookie-year PPR beyond draft capital",
           "design": "walk-forward by draft class (2008-2025), per-position ridge, bootstrap by class",
           "n_prospects": t.height, "coverage": {"combine_row": 1 - float(athletic_present["no_combine"].mean()),
                                                 "forty": 1 - float(athletic_present["forty_missing"].mean())},
           "all": _block(w),
           "by_position": {p: _block(w.filter(pl.col("position") == p)) for p in ("QB", "RB", "WR")},
           "late_picks_gt100": _block(w.filter(pl.col("pick") > 100)),
           "round1": _block(w.filter(pl.col("pick") <= 32)),
           "alpha_sensitivity": alpha_sensitivity(t),
           # prospects whose draft record could not be joined to a weekly-stats id were scored as 0 points; check that this is not driving the result
           "unmatched_ids": {"n_unmatched_through_2025": athletic_present.filter(pl.col("player_id").is_null()).height,
                             "excluding_unmatched": _block(walk_forward(t.filter(pl.col("player_id").is_not_null() | (pl.col("cls") > 2025))))}}
    rows = comps(t)
    d = settings.data_dir / "prospects"
    d.mkdir(parents=True, exist_ok=True)
    (d / "comps.json").write_text(json.dumps(rows, default=float), encoding="utf-8")
    dash = ROOT / "dashboard" / "data"
    dash.mkdir(parents=True, exist_ok=True)
    (dash / "prospects.json").write_text(json.dumps([r for r in rows if r["cls"] >= 2016], default=float, separators=(",", ":")), encoding="utf-8")
    (settings.data_dir / "runs" / f"prospects_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
