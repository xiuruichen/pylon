"""Assemble dashboard/dist/index.html (standalone, no server) and the artifact-ready variant.

The payload embeds every forecast in dashboard/data, the prospect comps, and a compact track record read from the saved result files.
"""
import hashlib
import json
import re

from nflml.config import ROOT, settings

NAMES = {"l0": "rolling average", "vegas_naive": "Vegas-naive", "ecr_wf": "calibrated consensus", "sim": "simulator",
         "stack_5050": "50/50 blend", "stack_v2": "stacker"}


def _latest(pattern: str) -> dict:
    files = sorted((settings.data_dir / "runs").glob(pattern))
    return json.loads(files[-1].read_text(encoding="utf-8"))


def track_record() -> dict | None:
    try:
        v2 = _latest("stacker_v2_eval_2*.json")
        act = _latest("active_eval_2*.json")
        pro = _latest("prospects_2*.json")
        final = json.loads((ROOT / "docs" / "results" / "final_test_2022_2025.json").read_text(encoding="utf-8"))
    except (IndexError, FileNotFoundError):
        return None
    lb = v2["leaderboard_2024_2026"]
    bands = v2["bands_2024_2026"]
    sums = {}
    arch = ROOT / "forecasts" / "live"
    if (arch / "SHA256SUMS").exists():
        for line in (arch / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
            if line.strip():
                digest, name = line.split(" *", 1)
                sums[name.strip()] = digest
    live = []
    for p in sorted(arch.glob("forecast_*.json")):
        f = json.loads(p.read_text(encoding="utf-8"))
        score_path = arch / "scores" / p.name.replace("forecast_", "score_")
        scored = None
        if score_path.exists():
            s = json.loads(score_path.read_text(encoding="utf-8"))
            if "conditional_mae" in s:
                scored = {"stack": s["conditional_mae"]["stack_cond"], "consensus": s["conditional_mae"]["ecr_cond"]}
        live.append({"season": f["season"], "week": f["week"], "model": f.get("model_version", "stacker-v1"), "generated_at": f["generated_at"],
                     "sha256": sums.get(p.name, ""), "scored": scored})
    replay = []
    for p in sorted((ROOT / "forecasts" / "replay").glob("replay_summary_*.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        replay.append({"season": s["season"], "weeks": f"{min(s['weeks'])}-{max(s['weeks'])}", "rows": s["conditional_rows"],
                       "stack": s["conditional_mae"]["stack_cond"], "consensus": s["conditional_mae"]["ecr_cond"], "sim": s["conditional_mae"]["sim_cond"],
                       "diff": s["mae_diff_ci95"]["stack_minus_consensus"], "cov90": s["coverage_90"],
                       "uncond_stack": s["unconditional_mae"]["stack_x_p_active"], "uncond_consensus": s["unconditional_mae"]["consensus_x_appearance_rate"],
                       "weeks_won": sum(1 for w in s["per_week"] if "conditional_mae" in w and w["conditional_mae"]["stack_cond"] < w["conditional_mae"]["ecr_cond"]),
                       "weeks_scored": sum(1 for w in s["per_week"] if "conditional_mae" in w)})
    return {
        "replay": replay,
        "ladder": [{"name": NAMES[k], **{m: lb[k][m] for m in ("mae", "rmse", "spearman")}} for k in NAMES],
        "ladder_note": f"walk-forward 2024-2026, played QB/RB/WR with a consensus rank (n = {v2['universe_rows_2024_2026']:,})",
        "stack_vs_ecr": v2["mae_diff_ci95"]["stack_v2_minus_ecr_wf"],
        "locked": {"seasons": "2022-2025", "sim_mae": final["leaderboard"]["sim"]["mae"], "ecr_mae": final["leaderboard"]["ecr"]["mae"],
                   "diff": final["mae_diff_ci95"]["sim_minus_ecr"]},
        "bands": {"conf": [bands["conformal_stack"][k] for k in ("cov50", "cov80", "cov90", "cov95")],
                  "raw50": bands["raw_simulator"]["cov50"], "raw90": bands["raw_simulator"]["cov90"]},
        "p_active": {"auc": act["probabilities"]["model"]["auc"], "auc_rate": act["probabilities"]["appearance_rate"]["auc"]},
        "prospects": {"m1": pro["all"]["rmse"]["M1_capital"], "m3": pro["all"]["rmse"]["M3_capital_athletic"],
                      "delta": pro["all"]["delta_rmse_ci95"]["M3_capital_athletic_minus_M1_capital"]},
        "live": live,
    }


def games_view() -> dict | None:
    """Newest archived game forecast plus the walk-forward scoreboard (development and the once-scored locked season) of the game-result models."""
    files = sorted((ROOT / "forecasts" / "games").glob("games_*.json"))
    if not files:
        return None
    fc = json.loads(files[-1].read_text(encoding="utf-8"))
    ev = {}
    for key, pattern in (("dev", "games_eval_dev_2*.json"), ("locked", "games_eval_LOCKED_2025_2*.json")):
        try:
            r = _latest(pattern)
        except (IndexError, FileNotFoundError):
            continue
        ev[key] = {"seasons": r["seasons"], "n_games": r["n_games"],
                   "models": {n: {"logloss": m["metrics"]["logloss"], "margin_crps": m["metrics"]["margin_crps"],
                                  "vs_vegas": m["vs_vegas"].get("logloss")} for n, m in r["models"].items()}}
    return {"forecast": fc, "eval": ev, "sha256": hashlib.sha256(files[-1].read_bytes()).hexdigest()}


def espn_ids(forecasts: list[dict]) -> dict:
    """ESPN athlete id -> nflverse id for every forecast player (the Live tab links box-score lines to forecasts by id, never by name)."""
    import polars as pl

    p = settings.raw_dir / "ff_playerids.parquet"
    if not p.exists():
        return {}
    want = {pl_["id"] for f in forecasts for pl_ in f["players"]}
    d = pl.read_parquet(p).filter(pl.col("gsis_id").is_in(list(want)) & pl.col("espn_id").is_not_null())
    return {str(int(r["espn_id"])): r["gsis_id"] for r in d.iter_rows(named=True)}


def payload() -> dict:
    data = ROOT / "dashboard" / "data"
    forecasts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(data.glob("forecast_*.json"))]
    forecasts.sort(key=lambda f: (f["season"], f["week"], f.get("model_version", "stacker-v1")))
    pro = data / "prospects.json"
    drives = {}
    for p in sorted(data.glob("drives_*.json")):   # drive simulations, keyed like the forecast they were built from
        d = json.loads(p.read_text(encoding="utf-8"))
        drives[f"{d['season']}-{d['week']}-{d.get('model_version') or 'stacker-v1'}"] = d
    dec = data / "decisions.json"
    rat = data / "ratings.json"
    wire = data / "wire.json"   # injury-report change feed (nflml wire-build); absent until the first capture
    return {"espn_ids": espn_ids(forecasts), "wire": json.loads(wire.read_text(encoding="utf-8")) if wire.exists() else None, "ratings": json.loads(rat.read_text(encoding="utf-8")) if rat.exists() else None, "decisions": json.loads(dec.read_text(encoding="utf-8")) if dec.exists() else None, "forecasts": forecasts, "prospects": json.loads(pro.read_text(encoding="utf-8")) if pro.exists() else [], "record": track_record(),
            "drives": drives, "games": games_view()}


def build() -> str:
    html = (ROOT / "dashboard" / "index.html").read_text(encoding="utf-8")
    body = json.dumps(payload(), separators=(",", ":"), default=float).replace("</", "<\\/")
    out = ROOT / "dashboard" / "dist" / "index.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("/*__DATA__*/null", body), encoding="utf-8")
    return str(out)


def build_artifact() -> str:
    """Page-body variant for publishing as an artifact (no doctype/html/head/body wrapper)."""
    full = (ROOT / "dashboard" / "dist" / "index.html").read_text(encoding="utf-8")
    style = re.search(r"<style>.*?</style>", full, re.S).group(0)
    body = re.search(r"<body>(.*)</body>", full, re.S).group(1)
    head = "<title>Pylon · forecasts</title>\n" + '<meta name="claude:viewport-fit-sides" content="cover">\n'
    out = ROOT / "dashboard" / "dist" / "artifact.html"
    out.write_text(head + style + "\n" + body, encoding="utf-8")
    return str(out)
