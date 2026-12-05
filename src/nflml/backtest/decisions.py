"""Decision layer: start/sit accuracy and lineup win probability against ADP-drafted opponents (validation 2021).

League stand-in: 12 teams snake-draft QB/RB/WR from the PRESEASON FantasyPros redraft-overall ranking (no free ADP
archive exists). Lineup: 1 QB, 2 RB, 2 WR, 1 FLEX(RB/WR). Conditional on playing, like every other rung.
"""
import json
from datetime import datetime

import numpy as np
import polars as pl

from nflml.backtest.dataset import _raw
from nflml.backtest.stack import validation_frame
from nflml.config import settings
from nflml.eval.decisions import accuracy, pairwise_by_week, paired_boot_acc
from nflml.tracking.provenance import stamp

FORECASTERS = ["ecr", "l0", "vegas_naive", "sim", "stack_5050", "ecr_vegas_5050"]
SLOTS = [("QB", {"QB"}), ("RB", {"RB"}), ("RB", {"RB"}), ("WR", {"WR"}), ("WR", {"WR"}), ("FLEX", {"RB", "WR"})]
N_TEAMS, ROSTER = 12, 12
CAPS = {"QB": 2, "RB": 6, "WR": 6}


def preseason_draft(season: int, pool: set[str], pos_of: dict[str, str]) -> list[list[str]]:
    ids = _raw("ff_playerids").select(pl.col("fantasypros_id").cast(pl.Utf8).alias("fp_id"), pl.col("gsis_id").alias("player_id")).drop_nulls().unique("fp_id")
    kick = pl.date(season, 9, 8)
    r = _raw("ff_rankings").filter((pl.col("page_type") == "redraft-overall") & (pl.col("scrape_date") <= kick)
                                    & (pl.col("scrape_date") >= pl.date(season, 7, 1)))
    r = r.filter(pl.col("scrape_date") == r["scrape_date"].max())
    r = r.select(pl.col("id").cast(pl.Utf8).alias("fp_id"), "ecr").join(ids, on="fp_id").sort("ecr")
    order = [p for p in r["player_id"].to_list() if p in pool]
    teams: list[list[str]] = [[] for _ in range(N_TEAMS)]
    taken: set[str] = set()
    for rnd in range(ROSTER):
        seq = range(N_TEAMS) if rnd % 2 == 0 else range(N_TEAMS - 1, -1, -1)
        for t in seq:
            for p in order:
                if p in taken:
                    continue
                if sum(pos_of[q] == pos_of[p] for q in teams[t]) >= CAPS[pos_of[p]]:
                    continue
                teams[t].append(p); taken.add(p); break
    return teams


def pick_lineup(avail: list[tuple[str, str, float]]) -> list[str | None]:
    """Greedy by score: QB, 2 RB, 2 WR, then FLEX from the leftover RB/WR. Returns player ids per slot (None if empty)."""
    left = sorted(avail, key=lambda x: -x[2])
    lineup: list[str | None] = []
    used: set[str] = set()
    for _, elig in SLOTS[:5]:
        pick = next((p for p in left if p[1] in elig and p[0] not in used), None)
        lineup.append(pick[0] if pick else None)
        if pick: used.add(pick[0])
    fl = next((p for p in left if p[1] in {"RB", "WR"} and p[0] not in used), None)
    lineup.append(fl[0] if fl else None)
    return lineup


def conditional_sims(m, ev: pl.DataFrame, n: int, rng) -> dict[str, np.ndarray]:
    """row `_i` -> (n,) joint-aligned sims conditional on all of that team-game's evaluated players being active."""
    out = {}
    for _, g in ev.group_by("season", "week", "team"):
        cols = g["_i"].to_numpy()
        mask = m.active[:, cols].all(1)
        if mask.sum() >= 100:
            idx = rng.choice(np.where(mask)[0], n)
            C = m.raw[idx][:, cols].astype(float)
        else:
            C = m.samples[:n][:, cols].astype(float)
        for j, i in enumerate(cols):
            out[int(i)] = C[:, j]
    return out


def optimize_pwin(start: list, bench_by: dict, sims: dict, opp_total: np.ndarray, pos: dict) -> list:
    """Local search over single swaps to maximize P(own lineup total > opponent total)."""
    def pw(lu):
        tot = sum((sims[p] for p in lu if p is not None), np.zeros_like(opp_total))
        return float(((tot > opp_total).mean() + 0.5 * (tot == opp_total).mean()))
    lu, best = list(start), pw(start)
    for _ in range(4):
        improved = False
        for k, (_, elig) in enumerate(SLOTS):
            for cand in bench_by:
                if cand in lu or pos[cand] not in elig:
                    continue
                trial = lu.copy(); trial[k] = cand
                v = pw(trial)
                if v > best + 1e-9:
                    lu, best, improved = trial, v, True
        if not improved:
            break
    return lu


def evaluate_decisions(ev: pl.DataFrame, m, seasons: list[int], forecasters: list[str] | None = None, baseline: str = "ecr") -> dict:
    """Start/sit accuracy + lineup win rates for the given evaluated frame. Week keys are (season, week)."""
    forecasters = forecasters or FORECASTERS
    cols = list(dict.fromkeys([*forecasters, "l0"]))
    acc = {}
    for gap, name in ((0.0, "all_pairs"), (5.0, "gap_ge_5")):
        by = {c: pairwise_by_week(ev, c, min_gap=gap) for c in cols}
        acc[name] = {"accuracy": {c: accuracy(v) for c, v in by.items()},
                     "diff_vs_ecr_ci95": {c: paired_boot_acc(by[c], by[baseline]) for c in by if c != baseline}}
    rng = np.random.default_rng(0)
    pos_of = {r["player_id"]: r["position"] for r in ev.select("player_id", "position").unique().iter_rows(named=True)}
    sims = conditional_sims(m, ev, 500, rng) if m is not None else {}
    evd = {(r["season"], r["week"], r["player_id"]): r for r in ev.iter_rows(named=True)}
    res = {f: {"pts": [], "win": []} for f in [*forecasters, *(["sim_pwin"] if m is not None else [])]}
    wk_of = []
    for season in seasons:
        teams = preseason_draft(season, {p for (s_, _, p) in evd if s_ == season}, pos_of)
        for w in sorted({w for (s_, w, _) in evd if s_ == season}):
            lineups = {}
            for t, roster in enumerate(teams):
                avail = [(p, pos_of[p]) for p in roster if (season, w, p) in evd]
                for f in forecasters:
                    lineups[(t, f)] = pick_lineup([(p, ps, evd[(season, w, p)][f]) for p, ps in avail])
            real = lambda lu: sum(evd[(season, w, p)]["ppr_points"] for p in lu if p is not None)
            for t in range(N_TEAMS):
                o = (t + w) % N_TEAMS
                if o == t: o = (t + 1) % N_TEAMS
                opp_lu = lineups[(o, baseline)]
                opp_real = real(opp_lu)
                for f in forecasters:
                    mine = real(lineups[(t, f)])
                    res[f]["pts"].append(mine); res[f]["win"].append(float(mine > opp_real) + 0.5 * float(mine == opp_real))
                avail = [p for p in teams[t] if (season, w, p) in evd]
                if m is None:
                    wk_of.append(season * 100 + w)
                    continue
                if avail and any(p is not None for p in lineups[(t, "sim")]):
                    opp_tot = sum((sims[int(evd[(season, w, p)]["_i"])] for p in opp_lu if p is not None), np.zeros(500))
                    simsd = {p: sims[int(evd[(season, w, p)]["_i"])] for p in avail}
                    mine = real(optimize_pwin(lineups[(t, "sim")], {p: 1 for p in avail}, simsd, opp_tot, pos_of))
                else:
                    mine = real(lineups[(t, "sim")])
                res["sim_pwin"]["pts"].append(mine); res["sim_pwin"]["win"].append(float(mine > opp_real) + 0.5 * float(mine == opp_real))
                wk_of.append(season * 100 + w)
    wk = np.array(wk_of)
    idxs = [np.where(wk == u)[0] for u in np.unique(wk)]
    brng = np.random.default_rng(1)
    def boot(a, b, key, n=2000):
        d = np.array(res[a][key]) - np.array(res[b][key])
        bs = [d[np.concatenate([idxs[i] for i in brng.integers(0, len(idxs), len(idxs))])].mean() for _ in range(n)]
        return [float(d.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975))]
    return {"n_matchups": len(wk), "pairwise_accuracy": acc,
            "lineups": {f: {"mean_points": float(np.mean(v["pts"])), "win_rate_vs_ecr_opponents": float(np.mean(v["win"]))} for f, v in res.items()},
            "lineup_points_diff_vs_ecr_ci95": {f: boot(f, baseline, "pts") for f in res if f != baseline},
            "lineup_win_diff_vs_ecr_ci95": {f: boot(f, baseline, "win") for f in res if f != baseline},
            "league": {"teams": N_TEAMS, "roster": ROSTER, "lineup": "1QB 2RB 2WR 1FLEX", "draft": "snake from preseason ECR redraft-overall"}}


def run_decisions(n_sims: int = 1000) -> dict:
    df, ev, m = validation_frame(n_sims)
    out = {**stamp(), **evaluate_decisions(ev, m, [2021])}
    d = settings.data_dir / "runs"
    (d / f"decisions_{datetime.now():%Y%m%d_%H%M%S}.json").write_text(json.dumps(out, indent=2, default=float))
    return out
