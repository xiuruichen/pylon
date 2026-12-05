"""T5: walk-forward evaluation of stacker v2 designs, conformal bands, and the unconditional (P(active)-weighted) product.

Designs and the selection rule were declared in docs/overnight/PLAN.md before any result: lowest mean MAE over held-out 2024
and 2025 (each season predicted from earlier seasons only); 2026 is confirmation. Exploratory (these seasons were seen).
"""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.walkforward import FINAL
from nflml.config import settings
from nflml.eval.metrics import mae, mean_spearman, paired_bootstrap_mae, rmse
from nflml.models.stacker_v2 import DESIGNS, StackerV2, apply_bands, residual_quantiles
from nflml.tracking.provenance import stamp

PRODUCTION = "A_lin_v1"   # frozen in configs/preregistration_2026_w13_w18.json; used by nflml.forecast
SELECT, CONFIRM = [2024, 2025], [2026]
TEST = [2022, 2023, 2024, 2025, 2026]
OLD_TABLE = settings.data_dir / "predictions" / "old" / "ev_walkforward_v1.parquet"
PACTIVE = settings.data_dir / "predictions" / "p_active_walkforward.parquet"


def _block(e: pl.DataFrame, cols: list[str]) -> dict:
    y = e["ppr_points"].to_numpy()
    return {c: {"mae": mae(y, e[c].to_numpy()), "rmse": rmse(y, e[c].to_numpy()), "spearman": mean_spearman(e, c)} for c in cols}


def _interval_score(y, lo, hi, alpha):
    return float(np.mean((hi - lo) + (2 / alpha) * np.clip(lo - y, 0, None) + (2 / alpha) * np.clip(y - hi, 0, None)))


def run_stacker_v2_eval() -> dict:
    ev = pl.read_parquet(FINAL).with_columns(pl.col("ppr_actual").alias("ppr_points"))
    played = ev.filter(pl.col("played") & pl.col("sim").is_not_null())
    preds = {d: [] for d in DESIGNS}
    for s in TEST:
        tr, te = ev.filter(pl.col("season") < s), played.filter(pl.col("season") == s)
        for d in DESIGNS:
            preds[d].append(te.with_columns(pl.Series("stack", StackerV2(d).fit(tr).predict(te))))
    table = {}
    for d, parts in preds.items():
        e = pl.concat(parts)
        by = {int(s): mae(g["ppr_points"].to_numpy(), g["stack"].to_numpy()) for (s,), g in e.group_by("season")}
        table[d] = {"select_mean_mae": float(np.mean([by[s] for s in SELECT])), "mae_by_season": dict(sorted(by.items()))}
    rule_choice = min(table, key=lambda k: table[k]["select_mean_mae"])
    # The four designs are statistically tied, so the rule's pick can flip with Monte Carlo noise (it did between two builds).
    # The pre-registered production design is fixed; every production artifact below (bands, residual pool, unconditional, decisions) uses it.
    chosen = PRODUCTION

    e = pl.concat(preds[chosen]).rename({"stack": "stack_v2"})
    a = pl.concat(preds["A_lin_v1"]).select("season", "week", "team", "player_id", pl.col("stack").alias("stack_v1"))
    e = e.join(a, on=["season", "week", "team", "player_id"], how="left").with_columns(((pl.col("sim") + pl.col("ecr_wf")) / 2).alias("stack_5050"))
    uni = e.drop_nulls(["ecr_wf", "l0", "stack_v2", "stack_v1"]).filter(pl.col("season").is_in(SELECT + CONFIRM))   # fair universe vs consensus
    cols = ["l0", "vegas_naive", "ecr_wf", "sim", "stack_5050", "stack_v1", "stack_v2"]
    out = {**stamp(), "exploratory": True, "chosen": chosen, "production_design": PRODUCTION, "rule_choice": rule_choice, "designs": table,
           "selection_rule": "lowest mean MAE on held-out 2024-2025; 2026 confirmation (designs are tied; production design is the pre-registered A)",
           "universe_rows_2024_2026": uni.height, "leaderboard_2024_2026": _block(uni, cols),
           "mae_diff_ci95": {f"{x}_minus_{y}": paired_bootstrap_mae(uni, x, y) for x, y in
                             [("stack_v2", "ecr_wf"), ("stack_v2", "stack_v1"), ("stack_v2", "stack_5050"), ("stack_v2", "sim")]},
           "confirm_2026_mae": {c: mae(g["ppr_points"].to_numpy(), g[c].to_numpy()) for c in cols for g in [uni.filter(pl.col("season") == 2026)]},
           "all_played_2024_2026": _block(e.filter(pl.col("season").is_in(SELECT + CONFIRM)).drop_nulls(["l0", "stack_v2"]), ["l0", "sim", "stack_v2"])}

    # decisions for THIS stacker (start/sit accuracy; lineups vs calibrated-consensus lineups), same fair universe, 2024-2026
    from nflml.backtest.decisions import evaluate_decisions

    out["decisions"] = evaluate_decisions(uni, None, SELECT + CONFIRM, forecasters=["ecr_wf", "stack_v2", "stack_5050", "sim"], baseline="ecr_wf")

    # held-out evidence that the QB fixes worked: simulator bias by position, old table vs rebuilt table
    if OLD_TABLE.exists():
        old = pl.read_parquet(OLD_TABLE).filter(pl.col("played") & pl.col("sim").is_not_null() & pl.col("season").is_in(TEST))
        bias = lambda t: {p[0]: float((g["sim"] - g["ppr_actual"]).mean()) for p, g in t.filter(pl.col("season").is_in(TEST)).group_by("position")}
        out["simulator_bias_by_position"] = {"before_qb_fix": bias(old), "after_qb_fix": bias(played)}
        out["simulator_mae_before_after"] = {"before": float((old["sim"] - old["ppr_actual"]).abs().mean()), "after": float((played.filter(pl.col("season").is_in(TEST))["sim"] - played.filter(pl.col("season").is_in(TEST))["ppr_actual"]).abs().mean())}

    # conformal bands: residuals of earlier held-out seasons only
    res = e.with_columns((pl.col("ppr_points") - pl.col("stack_v2")).alias("resid"))
    banded = []
    for s in (2024, 2025, 2026):
        rq = residual_quantiles(res.filter(pl.col("season") < s))
        te = res.filter(pl.col("season") == s)
        banded.append(apply_bands(te, te["stack_v2"].to_numpy(), rq))
    b = pl.concat(banded)
    y = b["ppr_points"].to_numpy()
    cov = lambda lo, hi: float(((y >= lo) & (y <= hi)).mean())
    raw = {"cov50": cov(b["sim_q25"].to_numpy(), b["sim_q75"].to_numpy()), "cov90": cov(b["sim_q05"].to_numpy(), b["sim_q95"].to_numpy()),
           "width50": float((b["sim_q75"] - b["sim_q25"]).mean()), "width90": float((b["sim_q95"] - b["sim_q05"]).mean()),
           "interval_score90": _interval_score(y, b["sim_q05"].to_numpy(), b["sim_q95"].to_numpy(), 0.10)}
    conf = {"cov50": cov(b["lo50"].to_numpy(), b["hi50"].to_numpy()), "cov80": cov(b["lo80"].to_numpy(), b["hi80"].to_numpy()),
            "cov90": cov(b["lo90"].to_numpy(), b["hi90"].to_numpy()), "cov95": cov(b["lo95"].to_numpy(), b["hi95"].to_numpy()),
            "width50": float((b["hi50"] - b["lo50"]).mean()), "width90": float((b["hi90"] - b["lo90"]).mean()),
            "interval_score90": _interval_score(y, b["lo90"].to_numpy(), b["hi90"].to_numpy(), 0.10)}
    out["bands_2024_2026"] = {"raw_simulator": raw, "conformal_stack": conf, "n": b.height,
                              "coverage_by_position_90": {p[0]: float(((g["ppr_points"] >= g["lo90"]) & (g["ppr_points"] <= g["hi90"])).mean()) for p, g in b.group_by("position")}}

    # unconditional expected points: chosen stacker x P(active) (T3) vs stacker v1 x appearance rate vs oracle
    if PACTIVE.exists():
        pa = pl.read_parquet(PACTIVE).select("season", "week", "team", "player_id", "p_model")
        allr = []
        for s in TEST:
            tr, te = ev.filter(pl.col("season") < s), ev.filter((pl.col("season") == s) & pl.col("sim").is_not_null())
            m2, m1 = StackerV2(chosen).fit(tr), StackerV2("A_lin_v1").fit(tr)
            allr.append(te.with_columns(pl.Series("c2", m2.predict(te)), pl.Series("c1", m1.predict(te))))
        u = pl.concat(allr).join(pa, on=["season", "week", "team", "player_id"], how="inner").with_columns(
            (pl.col("c1") * pl.col("p_active")).alias("u_v1_rate"), (pl.col("c2") * pl.col("p_model")).alias("u_v2_model"),
            (pl.col("c2") * pl.col("played").cast(pl.Float64)).alias("u_oracle"))
        out["unconditional_points"] = {"n": u.height, **_block(u, ["u_v1_rate", "u_v2_model", "u_oracle"]),
                                       "mae_diff_ci95": {"u_v2_model_minus_u_v1_rate": paired_bootstrap_mae(u, "u_v2_model", "u_v1_rate")}}

    # persist production artifacts: residual table for conformal bands + the choice
    pdir = settings.data_dir / "predictions"
    res.select("season", "week", "team", "player_id", "position", "sim_sd", "resid", "stack_v2").write_parquet(pdir / "conformal_residuals.parquet")
    (pdir / "stacker_v2_choice.json").write_text(json.dumps({"design": chosen, "git_sha": out["git_sha"]}), encoding="utf-8")
    (settings.data_dir / "runs" / f"stacker_v2_eval_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out
