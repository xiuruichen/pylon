"""A play-by-play DRIVE simulator fitted on nflverse play-by-play, tied to the layered game simulator.

Why: the game simulator forecasts a team's points; this module shows HOW a drive unfolds (downs, distances, field position, who touches
the ball) with a model whose every ingredient is estimated from past plays (fit through the season BEFORE the one being forecast).

Model (per offensive drive, no clock):
  start spot       empirical distribution of first-snap field position
  play call        P(pass | down, distance class, field zone), shrunk to the down mean; logit-shifted to the game's simulated pass rate
  4th down         empirical go / field goal / punt policy by distance and field zone
  pass             sack / interception / completion / incompletion by distance class and red zone; (air yards, yards) pairs are bootstrapped
  run              yards bootstrapped by distance class and red zone; fumbles lost at empirical rates
  field goal       logistic make probability in distance
  scoring level    one multiplier on positive yardage per offense, tuned so expected points per drive match the game simulator's projected
                   points (a CALIBRATION target, not a validation; see docs/results/drive_sim.md for the held-out validation of the
                   untuned model)
Not modelled: clock and end-of-half drives, penalties, 2-point tries, defensive and special-teams scores.
"""
import json
import math
import random
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import polars as pl

from nflml.config import ROOT, settings

PTS = {"TD": 7.0, "FG": 3.0, "Missed FG": 0.0, "Punt": 0.0, "Turnover": 0.0, "Downs": 0.0}
RESULTS = list(PTS)
ACTUAL_MAP = {"Touchdown": "TD", "Field goal": "FG", "Missed field goal": "Missed FG", "Punt": "Punt", "Turnover": "Turnover",
              "Opp touchdown": "Turnover", "Turnover on downs": "Downs"}   # End of half / Safety are excluded (no clock, no safeties)


SCRIM = ("pass", "run", "sack")


def ytg_cls(y: float) -> int:
    """Distance-to-go class: 1, 2, 3, 4-5, 6-7, 8-10, 11+ yards (fine enough that third-and-1 and third-and-3 are not pooled)."""
    return 0 if y <= 1 else 1 if y <= 2 else 2 if y <= 3 else 3 if y <= 5 else 4 if y <= 7 else 5 if y <= 10 else 6


def ytg4_cls(y: float) -> int:
    return 0 if y <= 2 else 1 if y <= 5 else 2 if y <= 9 else 3


def zone(yl: float) -> int:   # yl = yards to the opponent end zone
    return 0 if yl >= 60 else 1 if yl >= 40 else 2 if yl >= 25 else 3


def sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-z))


def logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


@dataclass
class DriveModel:
    through: int
    league_pass: float
    pass_p: dict = field(default_factory=dict)        # (down, ytgc, zone) -> P(pass)
    pass_outcome: dict = field(default_factory=dict)  # (dgrp, ytgc, rz) -> (p_sack, p_int, p_comp)
    comp_pool: dict = field(default_factory=dict)     # (dgrp, ytgc, rz) -> [(air, yards)]
    run_pool: dict = field(default_factory=dict)      # (dgrp, ytgc, rz) -> [yards]
    sack_yards: list = field(default_factory=list)
    fum_sack: float = 0.0
    fum_run: float = 0.0
    fum_comp: float = 0.0
    fourth: dict = field(default_factory=dict)        # (ytg4, zone) -> (p_go, p_fg, p_punt)
    fg_a: float = 5.0
    fg_b: float = -0.1
    p_pd: float = 0.0                                 # P(accepted defensive penalty on a 1st-3rd down snap)
    p_po: float = 0.0                                 # P(accepted offensive penalty on a 1st-3rd down snap)
    pen_def: list = field(default_factory=lambda: [5])
    pen_off: list = field(default_factory=lambda: [5])
    pen_def_auto: float = 0.0                         # share of defensive penalties that give an automatic first down
    starts: list = field(default_factory=lambda: [75])
    drives_per_game: float = 11.0
    drive_pts_per_game: float = 21.0
    tables: object = None                             # optional learned play tables (models/play_tables.py); None keeps the empirical pools

    def fg_make(self, dist: float) -> float:
        return sigmoid(self.fg_a + self.fg_b * dist)


def _scrimmage(d: pl.DataFrame) -> pl.DataFrame:
    return d.filter(pl.col("play_type").is_in(["pass", "run"]) & pl.col("down").is_not_null() & (pl.col("two_point_attempt").fill_null(0) != 1)
                    & pl.col("yards_gained").is_not_null())


WINDOW = None   # seasons of history used by default (None = all from 2016); chosen by the held-out check in docs/results/drive_sim.md


def fit(pbp: pl.DataFrame, through: int, window: int | None = None) -> DriveModel:
    """Fit on regular-season plays of seasons <= through only (and, with `window`, only the last `window` of them)."""
    window = window if window is not None else WINDOW
    lo = through - window + 1 if window else 0
    d = pbp.filter((pl.col("season_type") == "REG") & (pl.col("season") <= through) & (pl.col("season") >= lo) & pl.col("posteam").is_not_null())
    scr = _scrimmage(d).with_columns(
        (pl.col("play_type") == "pass").cast(pl.Int8).alias("is_pass"),
        pl.col("ydstogo").map_elements(ytg_cls, return_dtype=pl.Int8).alias("yc"),
        pl.col("yardline_100").map_elements(zone, return_dtype=pl.Int8).alias("zn"),
        (pl.col("yardline_100") <= 20).alias("rz"),
        pl.when(pl.col("down") == 1).then(0).when(pl.col("down") == 2).then(1).otherwise(2).cast(pl.Int8).alias("dg"),
        pl.col("down").cast(pl.Int8),
    )
    M = DriveModel(through=through, league_pass=float(scr["is_pass"].mean()))
    # play calling: shrink the (down, distance, zone) pass rate toward the down mean
    by_down = {r["down"]: r["m"] for r in scr.group_by("down").agg(pl.col("is_pass").mean().alias("m")).iter_rows(named=True)}
    for r in scr.group_by("down", "yc", "zn").agg(pl.col("is_pass").sum().alias("s"), pl.len().alias("n")).iter_rows(named=True):
        M.pass_p[(r["down"], r["yc"], r["zn"])] = (r["s"] + 20 * by_down[r["down"]]) / (r["n"] + 20)
    # pass outcomes and yardage pools
    ps = scr.filter(pl.col("is_pass") == 1).with_columns(
        (pl.col("sack") == 1).alias("is_sack"), (pl.col("interception") == 1).alias("is_int"), (pl.col("complete_pass") == 1).alias("is_comp"))
    for r in ps.group_by("dg", "yc", "rz").agg(pl.col("is_sack").mean().alias("sk"), pl.col("is_int").mean().alias("it"),
                                       pl.col("is_comp").mean().alias("cp")).iter_rows(named=True):
        M.pass_outcome[(r["dg"], r["yc"], r["rz"])] = (r["sk"], r["it"], r["cp"])
    comp = ps.filter(pl.col("is_comp") & pl.col("air_yards").is_not_null()).sort("season", "game_id", "yardline_100", "yards_gained", "air_yards")
    for key, g in comp.group_by(["dg", "yc", "rz"], maintain_order=True):
        M.comp_pool[(int(key[0]), int(key[1]), bool(key[2]))] = list(zip(g["air_yards"].to_list(), g["yards_gained"].to_list()))
    M.sack_yards = sorted(ps.filter(pl.col("is_sack"))["yards_gained"].to_list())
    M.fum_sack = float(ps.filter(pl.col("is_sack"))["fumble_lost"].fill_null(0).mean())
    M.fum_comp = float(ps.filter(pl.col("is_comp"))["fumble_lost"].fill_null(0).mean())
    rs = scr.filter(pl.col("is_pass") == 0)
    for key, g in rs.sort("season", "game_id", "yardline_100", "yards_gained").group_by(["dg", "yc", "rz"], maintain_order=True):
        M.run_pool[(int(key[0]), int(key[1]), bool(key[2]))] = g["yards_gained"].to_list()
    M.fum_run = float(rs["fumble_lost"].fill_null(0).mean())
    # 4th down policy: go / field goal / punt by distance and zone, with the zone marginal as prior
    f4 = d.filter((pl.col("down") == 4) & pl.col("play_type").is_in(["pass", "run", "field_goal", "punt"])).with_columns(
        pl.when(pl.col("play_type").is_in(["pass", "run"])).then(0).when(pl.col("play_type") == "field_goal").then(1).otherwise(2).alias("act"),
        pl.col("ydstogo").map_elements(ytg4_cls, return_dtype=pl.Int8).alias("y4"),
        pl.col("yardline_100").map_elements(zone, return_dtype=pl.Int8).alias("zn"))
    zone_marg = {r["zn"]: np.array([r["g"], r["f"], r["p"]], float) for r in f4.group_by("zn").agg(
        (pl.col("act") == 0).sum().alias("g"), (pl.col("act") == 1).sum().alias("f"), (pl.col("act") == 2).sum().alias("p")).iter_rows(named=True)}
    for r in f4.group_by("y4", "zn").agg((pl.col("act") == 0).sum().alias("g"), (pl.col("act") == 1).sum().alias("f"),
                                         (pl.col("act") == 2).sum().alias("p")).iter_rows(named=True):
        c = np.array([r["g"], r["f"], r["p"]], float) + 5 * zone_marg[r["zn"]] / zone_marg[r["zn"]].sum()
        M.fourth[(r["y4"], r["zn"])] = tuple((c / c.sum()).tolist())
    # field goal make probability: logistic in distance (plain Newton fit; no extra dependency)
    fg = d.filter((pl.col("play_type") == "field_goal") & pl.col("field_goal_result").is_in(["made", "missed", "blocked"]) & pl.col("kick_distance").is_not_null())
    X, y = fg["kick_distance"].to_numpy().astype(float), (fg["field_goal_result"] == "made").to_numpy().astype(float)
    M.fg_a, M.fg_b = _logistic(X, y)
    # accepted scrimmage penalties (replayed down): rates per snap on 1st-3rd down, yardage pools, automatic first downs
    pen = d.filter((pl.col("play_type") == "no_play") & (pl.col("penalty") == 1) & pl.col("down").is_between(1, 3)
                   & pl.col("penalty_team").is_not_null() & pl.col("penalty_yards").is_not_null())
    snaps = scr.filter(pl.col("down") <= 3).height + pen.height
    isoff = pen["penalty_team"] == pen["posteam"]
    po, pd_ = pen.filter(isoff), pen.filter(~isoff)
    M.p_po, M.p_pd = po.height / snaps, pd_.height / snaps
    M.pen_off = sorted(int(abs(v)) for v in po["penalty_yards"].to_list() if v)
    M.pen_def = sorted(int(abs(v)) for v in pd_["penalty_yards"].to_list() if v)
    M.pen_def_auto = float(pd_["first_down_penalty"].fill_null(0).mean())
    # drive starts and scale
    first = scr.group_by(["game_id", "posteam", "fixed_drive"], maintain_order=True).first()
    M.starts = sorted(first["yardline_100"].cast(pl.Int32).to_list())
    res = d.filter(pl.col("fixed_drive_result").is_not_null()).group_by("game_id", "posteam", "fixed_drive").agg(pl.col("fixed_drive_result").first().alias("r"))
    res = res.filter(pl.col("r") != "End of half")
    n_tg = d.select("game_id", "posteam").unique().height
    M.drives_per_game = res.height / n_tg
    pts = res["r"].replace_strict({"Touchdown": 7.0, "Field goal": 3.0}, default=0.0)
    M.drive_pts_per_game = float(pts.sum() / n_tg)
    return M


def _logistic(x: np.ndarray, y: np.ndarray, iters: int = 30) -> tuple[float, float]:
    A = np.column_stack([np.ones_like(x), x])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-A @ w))
        g = A.T @ (y - p)
        H = (A * (p * (1 - p))[:, None]).T @ A + 1e-9 * np.eye(2)
        w = w + np.linalg.solve(H, g)
    return float(w[0]), float(w[1])


def _get(table: dict, dg: int, yc: int, rz: bool, default=None):
    """Pool lookup with fallbacks (rare cells fall back to the 3rd/4th-down group, then to any cell of the same distance class)."""
    for k in ((dg, yc, rz), (2, yc, rz), (1, yc, rz), (0, yc, rz)):
        if k in table:
            return table[k]
    if default is not None:
        return default
    return next(v for k, v in table.items() if k[1] == yc)


def _cat(rng: random.Random, probs) -> int:
    r, c = rng.random(), 0.0
    for i, p in enumerate(probs):
        c += p
        if r < c:
            return i
    return len(probs) - 1


def _scale(y: float, mult: float) -> int:
    return int(round(y * mult)) if y > 0 else int(y)


def sim_drive(M: DriveModel, rng: random.Random, shift: float = 0.0, mult: float = 1.0, start: int | None = None,
              down0: int = 1, ytg0: int | None = None, knobs: dict | None = None) -> dict:
    """One drive from a start state (default: a fresh series from a sampled spot). Plays: down, ytg, yl (yards to goal before the snap), kind, air, yds, res.
    knobs (optional, from game_sim): mult_pass and mult_run replace `mult` for completions and runs; sack, int and fum scale those rates. Defaults change nothing."""
    kn = knobs or {}
    m_pass, m_run = kn.get("mult_pass", mult), kn.get("mult_run", mult)
    f_sack, f_int, f_fum = kn.get("sack", 1.0), kn.get("int", 1.0), kn.get("fum", 1.0)
    yl = start if start is not None else rng.choice(M.starts)
    yl = int(min(max(yl, 1), 99))
    yl0 = yl
    down, ytg, plays = down0, (ytg0 if ytg0 else min(10, yl)), []
    while True:
        if len(plays) >= 30:
            return {"plays": plays, "result": "Punt", "pts": 0.0, "start": yl0}
        play = {"d": down, "ytg": ytg, "yl": yl}
        if down == 4:
            act = _cat(rng, M.fourth.get((ytg4_cls(ytg), zone(yl)), (0.3, 0.3, 0.4)))
            if act == 1:
                made = rng.random() < M.fg_make(yl + 17)
                play.update(kind="fg", yds=0, res="made" if made else "missed")
                plays.append(play)
                return {"plays": plays, "result": "FG" if made else "Missed FG", "pts": 3.0 if made else 0.0, "start": yl0}
            if act == 2:
                play.update(kind="punt", yds=0, res="punt")
                plays.append(play)
                return {"plays": plays, "result": "Punt", "pts": 0.0, "start": yl0}
        if down < 4:   # accepted penalty: the down is replayed, with a spot change and sometimes an automatic first down
            u = rng.random()
            if u < M.p_pd:
                y = min(int(rng.choice(M.pen_def)), yl - 1)
                auto = rng.random() < M.pen_def_auto
                yl -= y
                ytg -= y
                plays.append({"d": down, "ytg": ytg + y, "yl": yl + y, "kind": "pen", "res": "pen_def", "yds": y, "air": 0})
                if auto or ytg <= 0:
                    down, ytg = 1, min(10, yl)
                continue
            if u < M.p_pd + M.p_po:
                y = min(int(rng.choice(M.pen_off)), 99 - yl)
                plays.append({"d": down, "ytg": ytg, "yl": yl, "kind": "pen", "res": "pen_off", "yds": -y, "air": 0})
                yl += y
                ytg += y
                continue
        play = {"d": down, "ytg": ytg, "yl": yl}
        yc, rz, dg = ytg_cls(ytg), yl <= 20, (0 if down == 1 else 1 if down == 2 else 2)
        tb = M.tables
        yq = min(max(yl, 1), 99)       # learned tables are indexed 1..99
        p_pass = sigmoid(logit(tb.call[down, min(ytg, 30), yq] if tb is not None else M.pass_p.get((down, yc, zone(yl)), M.league_pass)) + shift)
        turnover = False
        if rng.random() < p_pass:
            sk, it, cp = tb.outcome[down, min(ytg, 30), yq][:3].tolist() if tb is not None else _get(M.pass_outcome, dg, yc, rz, (.07, .025, .6))
            sk, it = min(sk * f_sack, 0.5), min(it * f_int, 0.3)
            u = rng.random()
            if u < sk:
                yds = int(rng.choice(M.sack_yards))
                play.update(kind="sack", air=0, res="sack")
                turnover = rng.random() < M.fum_sack * f_fum
            elif u < sk + it:
                yds = 0
                play.update(kind="pass", air=0, res="int")
                turnover = True
            elif u < sk + it + cp:
                air, yg = (0, tb.sample("comp", down, ytg, yq, rng)) if tb is not None else rng.choice(_get(M.comp_pool, dg, yc, rz))
                yds = _scale(yg, m_pass)
                play.update(kind="pass", air=int(min(air, max(yds, 0))), res="comp")
                turnover = rng.random() < M.fum_comp * f_fum
            else:
                yds = 0
                play.update(kind="pass", air=0 if tb is not None else int(max(rng.choice(_get(M.comp_pool, dg, yc, rz))[0], 0)), res="inc")
        else:
            yds = _scale(tb.sample("run", down, ytg, yq, rng) if tb is not None else rng.choice(_get(M.run_pool, dg, yc, rz)), m_run)
            play.update(kind="run", air=0, res="run")
            turnover = rng.random() < M.fum_run * f_fum
        yds = min(yds, yl)
        play["yds"] = yds
        if turnover and play["res"] != "int":
            play["res"] = "fum"
        if turnover:
            plays.append(play)
            return {"plays": plays, "result": "Turnover", "pts": 0.0, "start": yl0}
        if yds >= yl:       # crossed the goal line
            play["res"] = "td"
            plays.append(play)
            return {"plays": plays, "result": "TD", "pts": PTS["TD"], "start": yl0}
        yl -= yds
        ytg -= yds
        play["conv"] = ytg <= 0
        plays.append(play)
        if ytg <= 0:
            down, ytg = 1, min(10, yl)
        elif down == 4:
            return {"plays": plays, "result": "Downs", "pts": 0.0, "start": yl0}
        else:
            down += 1


def drive_stats(M: DriveModel, n: int, seed: int, shift: float = 0.0, mult: float = 1.0) -> dict:
    rng = random.Random(seed)
    ds = [sim_drive(M, rng, shift, mult) for _ in range(n)]
    out = {k: sum(d["result"] == k for d in ds) / n for k in RESULTS}
    out["pts"] = sum(d["pts"] for d in ds) / n
    out["plays"] = sum(sum(p["kind"] in SCRIM for p in d["plays"]) for d in ds) / n     # scrimmage plays only: punts, kicks, flags are not "plays" here
    out["yards"] = sum(sum(p["yds"] for p in d["plays"] if p["kind"] in SCRIM) for d in ds) / n
    c3 = {k: [0, 0] for k in range(7)}
    n_pass = n_scrim = 0
    for d in ds:
        for p in d["plays"]:
            if p["kind"] in SCRIM:
                n_scrim += 1
                n_pass += p["kind"] != "run"
            if p["d"] == 3 and p["kind"] in SCRIM:
                k = ytg_cls(p["ytg"])
                c3[k][1] += 1
                c3[k][0] += bool(p.get("conv")) or p["res"] == "td"
    out["third_down"] = {k: v[0] / max(v[1], 1) for k, v in c3.items()}
    out["pass_rate"] = n_pass / max(n_scrim, 1)          # dropbacks (passes and sacks) per scrimmage play, the game simulator's definition
    return out


def calibrate_shift(M: DriveModel, target_rate: float, mult: float = 1.0, seed: int = 13, n: int = 6000) -> float:
    """Bisect the logit shift of the play-calling model so the drives' dropback rate equals the game simulator's pass rate.
    (A fixed shift of logit(target) - logit(league) is only approximate: the realised rate depends on the down-and-distance mix.)"""
    lo, hi = -2.0, 2.0
    for _ in range(14):
        mid = (lo + hi) / 2
        if drive_stats(M, n, seed, mid, mult)["pass_rate"] < target_rate:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def calibrate_mult(M: DriveModel, target_pts: float, shift: float, seed: int = 11, n: int = 6000) -> float:
    """Bisect the yardage multiplier so expected points per drive hit the target (common random numbers, so the objective is smooth)."""
    lo, hi = 0.5, 1.8
    for _ in range(14):
        mid = (lo + hi) / 2
        if drive_stats(M, n, seed, shift, mid)["pts"] < target_pts:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ---------------------------------------------------------------- validation on a held-out season
def actual_drives(pbp: pl.DataFrame, season: int) -> pl.DataFrame:
    d = pbp.filter((pl.col("season_type") == "REG") & (pl.col("season") == season) & pl.col("posteam").is_not_null() & pl.col("fixed_drive_result").is_not_null())
    scr = _scrimmage(d)
    per = scr.group_by("game_id", "posteam", "fixed_drive").agg(pl.len().alias("plays"), pl.col("yards_gained").sum().alias("yards"))
    res = d.group_by("game_id", "posteam", "fixed_drive").agg(pl.col("fixed_drive_result").first().alias("r")).with_columns(
        pl.col("r").replace_strict(ACTUAL_MAP, default=None).alias("result")).drop_nulls("result")
    return res.join(per, on=["game_id", "posteam", "fixed_drive"], how="inner").with_columns(
        pl.col("result").replace_strict(PTS).alias("pts"))


def evaluate(test_season: int, n_sim: int = 60000, seed: int = 5, boot: int = 400, window: int | None = None) -> dict:
    """Fit through test_season-1; compare the UNTUNED model (multiplier 1, league pass rate) with that season's real drives."""
    from nflml.data.pbp import load_pbp

    pbp = load_pbp()
    M = fit(pbp, test_season - 1, window)
    sim = drive_stats(M, n_sim, seed)
    act = actual_drives(pbp, test_season)
    n = act.height
    metrics = {k: float((act["result"] == k).mean()) for k in RESULTS}
    metrics.update(pts=float(act["pts"].mean()), plays=float(act["plays"].mean()), yards=float(act["yards"].mean()))
    # game-clustered bootstrap CI of the actual metrics
    games = act["game_id"].unique().to_list()
    rng = np.random.default_rng(seed)
    arr ={k: (act["result"] == k).to_numpy().astype(float) for k in RESULTS}
    arr.update(pts=act["pts"].to_numpy(), plays=act["plays"].to_numpy().astype(float), yards=act["yards"].to_numpy().astype(float))
    gid = act["game_id"].to_numpy()
    idx_by_game = {g: np.where(gid == g)[0] for g in games}
    ci = {k: [] for k in arr}
    for _ in range(boot):
        pick = rng.choice(len(games), len(games))
        ix = np.concatenate([idx_by_game[games[i]] for i in pick])
        for k, v in arr.items():
            ci[k].append(v[ix].mean())
    cis = {k: [float(np.quantile(v, .025)), float(np.quantile(v, .975))] for k, v in ci.items()}
    rows = {k: {"sim": float(sim[k]), "actual": float(metrics[k]), "ci": cis[k], "inside": cis[k][0] <= sim[k] <= cis[k][1]} for k in arr}
    # third-down conversion by distance class, simulated vs real (a check on the play-calling and yardage models together)
    t3 = _scrimmage(pbp.filter((pl.col("season_type") == "REG") & (pl.col("season") == test_season) & (pl.col("down") == 3))).with_columns(
        pl.col("ydstogo").map_elements(ytg_cls, return_dtype=pl.Int8).alias("yc"),
        ((pl.col("first_down").fill_null(0) == 1) | (pl.col("touchdown").fill_null(0) == 1)).alias("conv"))
    third = {str(k): {"sim": float(sim["third_down"][k]), "actual": float(t3.filter(pl.col("yc") == k)["conv"].mean()),
                      "n": t3.filter(pl.col("yc") == k).height} for k in range(7)}
    return {"test_season": test_season, "fit_through": test_season - 1, "window": window or WINDOW, "n_actual_drives": n, "n_sim_drives": n_sim, "metrics": rows, "third_down": third,
            "league_pass": M.league_pass, "fg_coef": [M.fg_a, M.fg_b], "drives_per_game": M.drives_per_game,
            "excluded": "end-of-half drives, safeties; no penalties, clock or 2-point tries are modelled"}


# ---------------------------------------------------------------- per-game export for the dashboard
def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def team_offense(M: DriveModel, players: list[dict], team: str, opp: str, pass_rate: float, target_pts: float, season: int, week: int,
                 off_frac: float, n: int = 4000, k: int = 24, plays_target: float | None = None, n_ep: int = 500) -> dict:
    """Simulate one offense: tune scoring level to the game simulator, sample rosters once per drive, attribute touches, keep k logs."""
    mine = [p for p in players if p["team"] == team]
    qb = sorted([p for p in mine if p["pos"] == "QB"], key=lambda p: -p["expected"])[:1]
    skill = [p for p in mine if p["pos"] in ("RB", "WR")]
    other_t = max(0.0, 1 - sum(p.get("tgt_share") or 0 for p in mine if p["pos"] != "QB"))
    other_c = max(0.0, 1 - sum(p.get("carry_share") or 0 for p in mine))
    pts_drive = target_pts * off_frac / M.drives_per_game       # points from drives only: strip defensive and special-teams scoring
    # two calibrations against the game simulator: pass rate (play calling) first, then scoring level; one more pass so they agree jointly
    shift = calibrate_shift(M, pass_rate, 1.0, seed=_seed(season, week, team, "cal-pass"))
    mult = calibrate_mult(M, pts_drive, shift, seed=_seed(season, week, team, "cal"))
    shift = calibrate_shift(M, pass_rate, mult, seed=_seed(season, week, team, "cal-pass2"))
    mult = calibrate_mult(M, pts_drive, shift, seed=_seed(season, week, team, "cal2"))
    rng = random.Random(_seed(season, week, team, "sim"))
    cnt = {}
    drives = []
    for _ in range(n):
        d = sim_drive(M, rng, shift, mult)
        act = [p for p in skill if rng.random() < p["p_active"]]          # who is active is drawn ONCE per drive
        tw = [(p, max(p.get("tgt_share") or 0, 0)) for p in act] + [(None, other_t)]
        cw = [(p, max(p.get("carry_share") or 0, 0)) for p in act] + ([(qb[0], max(qb[0].get("carry_share") or 0, 0))] if qb else []) + [(None, other_c)]
        for pl_ in d["plays"]:
            who = None
            if pl_["kind"] == "pass" or pl_["kind"] == "sack":
                if pl_["kind"] == "pass":
                    who = _pick(rng, tw)
                    if who is not None:
                        cnt[(who["id"], "tgt")] = cnt.get((who["id"], "tgt"), 0) + 1
                pl_["passer"] = qb[0]["name"] if qb else None
            elif pl_["kind"] == "run":
                who = _pick(rng, cw)
                if who is not None:
                    cnt[(who["id"], "car")] = cnt.get((who["id"], "car"), 0) + 1
            pl_["who"] = who["name"] if who else None
            pl_["whop"] = who["pos"] if who else ("TE" if pl_["kind"] == "pass" else None)
        drives.append(d)
    outcomes = {r: sum(d["result"] == r for d in drives) / n for r in RESULTS}
    pts = sum(d["pts"] for d in drives) / n
    samples = [drives[i] for i in range(k)]
    # expected points and outcome odds from the state before every play of the sampled drives (continuation Monte Carlo from that exact
    # down, distance and spot, same tuned model): the drive's "win probability" curve
    for si, d in enumerate(samples):
        for j, pl_ in enumerate(d["plays"]):
            r2 = random.Random(_seed(season, week, team, "ep", si, j))
            cs = [sim_drive(M, r2, shift, mult, pl_["yl"], pl_["d"], pl_["ytg"]) for _ in range(n_ep)]
            pl_["ep"] = round(sum(c["pts"] for c in cs) / n_ep, 3)
            pl_["po"] = [round(sum(c["result"] == r for c in cs) / n_ep, 3) for r in RESULTS]
    scrim =[p for d in drives for p in d["plays"] if p["kind"] in SCRIM]
    ppd = len(scrim) / n
    return {"team": team, "opp": opp, "pass_rate": pass_rate, "pass_rate_sim": sum(p["kind"] != "run" for p in scrim) / max(len(scrim), 1),
            "target_pts": target_pts, "drive_pts_target": pts_drive, "mult": mult, "pass_shift": shift,
            "plays_target": plays_target, "plays_per_game": ppd * M.drives_per_game,
            "drives_per_game": M.drives_per_game, "outcomes": outcomes, "pts_per_drive": pts,
            "plays_per_drive": ppd,
            "yards_per_drive": sum(sum(p["yds"] for p in d["plays"] if p["kind"] in SCRIM) for d in drives) / n,
            "touches": [{"id": p["id"], "name": p["name"], "pos": p["pos"], "tgt": cnt.get((p["id"], "tgt"), 0) / n,
                         "car": cnt.get((p["id"], "car"), 0) / n} for p in qb + skill], "samples": samples}


def _pick(rng: random.Random, weighted: list):
    tot = sum(w for _, w in weighted)
    if tot <= 0:
        return None
    r = rng.random() * tot
    for p, w in weighted:
        r -= w
        if r <= 0:
            return p
    return weighted[-1][0]


def offense_points_fraction(through: int) -> float:
    """Share of a team's points that come from offensive drives (TD=7, FG=3 in the drive model), from seasons <= through."""
    from nflml.backtest.dataset import _raw
    from nflml.data.pbp import load_pbp

    M = fit(load_pbp(), through)
    s = _raw("schedules").filter((pl.col("game_type") == "REG") & (pl.col("season") <= through) & pl.col("home_score").is_not_null())
    pts = (s["home_score"].sum() + s["away_score"].sum()) / (2 * s.height)
    return float(M.drive_pts_per_game / pts)


def build_game_drives(season: int, week: int, forecast_path, out_path=None, n: int = 4000, k: int = 24) -> dict:
    from nflml.data.pbp import load_pbp

    fc = json.loads(forecast_path.read_text(encoding="utf-8"))
    pbp = load_pbp()
    M = fit(pbp, season - 1)
    frac = offense_points_fraction(season - 1)
    offs = {}
    for g in fc["games"]:
        for side, opp_side in (("home", "away"), ("away", "home")):
            team, opp = g[side], g[opp_side]
            offs[team] = team_offense(M, fc["players"], team, opp, g[f"pass_rate_{side}"], g[f"pts_{side}"], season, week, frac, n, k, g[f"plays_{side}"])
    out = {"season": season, "week": week, "model_version": fc.get("model_version"), "fit_through": season - 1, "offense_points_fraction": frac,
           "built_at": datetime.now(timezone.utc).isoformat(), "n_drives": n, "offenses": offs,
           "notes": ["Drives come from a play-level model fitted on 2016-%d play-by-play (no clock, no penalties, no 2-point tries)." % (season - 1),
                     "Scoring level per offense is tuned so expected points per drive match the game simulator's projected points (calibration, not validation).",
                     "Defensive and special-teams scoring is outside the drive model; the fraction of points from offensive drives is estimated from the training seasons."]}
    path = out_path or ROOT / "dashboard" / "data" / f"drives_{season}_w{week:02d}_{fc.get('model_version', 'v1')}.json"
    path.write_text(json.dumps(out, default=float), encoding="utf-8")
    return {"path": str(path), "teams": len(offs)}
