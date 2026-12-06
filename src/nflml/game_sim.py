"""Market-free generative game simulator (games-v2 candidate).

For each game, every offense's drive-model knobs are set from the point-in-time rating filters of seven components (see backtest/components.py): the filter's
prediction for "offense i against defense j at home or away" is already opponent-aware, and is mapped onto the drive model as
  pass_ypd, rush_ypc  yardage multipliers on positive plays (inverted from the league simulator's response at two multipliers, by linear interpolation)
  sack_rate, int_rate, fum_rate   rate multipliers on the league tables
  pass_rate           logit shift of the play-calling model
  drives              number of possessions
Possessions alternate; each start spot is drawn from the empirical start-spot distribution after the previous drive's result (score, punt, turnover);
points not scored by an offense (defensive and special-teams touchdowns, extra-point and two-point differences) are added at the league rate.
No betting-market input is used, and the points filter is NOT used to tune the simulator: scoring emerges from the components.

Known simplifications: no clock management, no two-minute drill or end-of-half logic, independent component filters (a team's pass and run strength are
treated as unrelated), rating uncertainty is not propagated (the simulator uses posterior means), league-average non-offensive scoring, overtime is a coin flip.
"""
import math
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np
import polars as pl
from scipy.stats import norm

from nflml import drive as dv
from nflml.backtest.components import COMPONENTS, to_native
from nflml.backtest.team_games import schedule_rows

RES_CAT = {"TD": "score", "FG": "score", "Punt": "punt", "Turnover": "turn", "Downs": "turn", "Missed FG": "turn"}


@dataclass
class Ref:
    """League-level response of the drive simulator at neutral knobs."""
    ypd: tuple          # net yards per dropback at multiplier 1.0 and 1.5
    ypc: tuple
    sack: float
    inter: float
    fum: float
    pass_rate: float


def _tally(ds: list) -> dict:
    db = att = sk = it = fu = ru = pl_n = 0
    yd_db = yd_ru = 0.0
    for d in ds:
        for p in d["plays"]:
            k = p["kind"]
            if k not in dv.SCRIM:
                continue
            pl_n += 1
            fu += p.get("res") == "fum"
            if k == "run":
                ru += 1
                yd_ru += p["yds"]
            else:
                db += 1
                yd_db += p["yds"]
                if k == "sack":
                    sk += 1
                else:
                    att += 1
                    it += p["res"] == "int"
    return {"ypd": yd_db / db, "ypc": yd_ru / ru, "sack": sk / db, "inter": it / max(att, 1), "fum": fu / pl_n, "pass_rate": db / pl_n}


def league_ref(M: dv.DriveModel, n: int = 12000, seed: int = 3) -> Ref:
    out = []
    for mult in (1.0, 1.5):
        rng = random.Random(seed)
        out.append(_tally([dv.sim_drive(M, rng, 0.0, mult) for _ in range(n)]))
    a, b = out
    return Ref((a["ypd"], b["ypd"]), (a["ypc"], b["ypc"]), a["sack"], a["inter"], a["fum"], a["pass_rate"])


def knobs_from(t: dict, ref: Ref, league_pass_rate: float, drive_offset: float = 0.0) -> dict:
    """t: the offense's predicted component values in native units. Returns sim_drive knobs, a play-calling shift and the drive count."""
    inv = lambda target, pair: float(np.clip(1.0 + 0.5 * (target - pair[0]) / (pair[1] - pair[0]), 0.4, 2.5))
    clip = lambda x: float(np.clip(x, 0.3, 3.0))
    pr = float(np.clip(t["pass_rate"], 0.3, 0.8))
    return {"mult_pass": inv(t["pass_ypd"], ref.ypd), "mult_run": inv(t["rush_ypc"], ref.ypc), "sack": clip(t["sack_rate"] / ref.sack), "int": clip(t["int_rate"] / ref.inter),
            "fum": clip(t["fum_rate"] / ref.fum), "shift": dv.logit(pr) - dv.logit(league_pass_rate), "drives": float(np.clip(t["drives"] - drive_offset, 8.0, 15.0))}


def fit_starts(pbp: pl.DataFrame, through: int) -> dict:
    """Start-spot lists (yards to goal) by what the previous drive did: score, punt, turn, or kick (first drive of a game)."""
    d = pbp.filter((pl.col("season_type") == "REG") & (pl.col("season") <= through) & pl.col("posteam").is_not_null())
    res = d.filter(pl.col("fixed_drive_result").is_not_null()).group_by("game_id", "fixed_drive").agg(pl.col("fixed_drive_result").first().alias("r"))
    cat = pl.when(pl.col("r").is_in(["Touchdown", "Field goal"])).then(pl.lit("score")).when(pl.col("r") == "Punt").then(pl.lit("punt")).when(
        pl.col("r").is_in(["Turnover", "Turnover on downs", "Missed field goal", "Opp touchdown", "Safety"])).then(pl.lit("turn")).otherwise(pl.lit("kick"))
    prev = res.with_columns((pl.col("fixed_drive") + 1).alias("fixed_drive"), cat.alias("cat")).select("game_id", "fixed_drive", "cat")
    first = dv._scrimmage(d).group_by("game_id", "fixed_drive", "posteam", maintain_order=True).first().select("game_id", "fixed_drive", "yardline_100")
    m = first.join(prev, on=["game_id", "fixed_drive"], how="left").with_columns(pl.col("cat").fill_null("kick"))
    out = {k: g["yardline_100"].cast(pl.Int32).to_list() for k, g in ((c[0], g) for c, g in m.group_by("cat"))}
    out.setdefault("kick", out.get("score", [75]))
    return out


def nonoff_rate(M: dv.DriveModel, through: int, sched: pl.DataFrame | None = None) -> float:
    """Expected points per team-game not scored on an offensive drive, as a league constant: mean points minus the drive model's own drive points."""
    s = schedule_rows(sched).filter((pl.col("season") <= through) & pl.col("home_score").is_not_null())
    mean_pts = float((s["home_score"].sum() + s["away_score"].sum()) / (2 * s.height))
    return max(mean_pts - M.drive_pts_per_game, 0.0)


def sim_game(M: dv.DriveModel, starts: dict, nonoff: float, kh: dict, ka: dict, n: int, seed: int) -> np.ndarray:
    """n simulated games, shape (n, 2): home points, away points."""
    rng = random.Random(seed)
    out = np.empty((n, 2))
    for i in range(n):
        todo = []
        for k in (kh, ka):
            x = k["drives"]
            todo.append(int(x) + (rng.random() < x - int(x)))
        pts = [0.0, 0.0]
        cur, cat = rng.random() < 0.5, "kick"      # True = home has the ball
        done = [0, 0]
        while done[0] < todo[0] or done[1] < todo[1]:
            j = 0 if cur else 1
            if done[j] >= todo[j]:
                cur = not cur
                continue
            kn = kh if cur else ka
            d = dv.sim_drive(M, rng, kn["shift"], 1.0, start=int(rng.choice(starts[cat])), knobs=kn)
            pts[j] += d["pts"]
            cat = RES_CAT[d["result"]]
            done[j] += 1
            cur = not cur
        for j in (0, 1):
            if nonoff > 0 and rng.random() < nonoff / 7.0:
                pts[j] += 7.0
        if pts[0] == pts[1]:
            pts[0 if rng.random() < 0.5 else 1] += 3.0
        out[i] = pts
    return out


_G = {}


def _init(M, starts, nonoff):
    _G.update(M=M, starts=starts, nonoff=nonoff)


def _chunk(job):
    gid, kh, ka, n, seed = job
    x = sim_game(_G["M"], _G["starts"], _G["nonoff"], kh, ka, n, seed)
    mar, tot = x[:, 0] - x[:, 1], x.sum(1)
    sd = max(float(mar.std()), 1e-6)
    return {"game_id": gid, "mu_margin": float(mar.mean()), "sd_margin": sd, "mu_total": float(tot.mean()), "sd_total": float(tot.std()),
            "p_freq": float((mar > 0).mean()), "p_home": float(norm.cdf(mar.mean() / sd)), "mu_home": float(x[:, 0].mean()), "mu_away": float(x[:, 1].mean())}


def component_frame(season: int, base=None, upto: bool = False) -> pl.DataFrame:
    """Per-game pre-game component predictions (native units) for both offenses, from the cached component filters. With upto=True: every game through `season`,
    all from the one run whose hyperparameters were fitted on seasons before `season` (same features for training and test rows)."""
    from nflml.backtest.bayes_eval import component_predictors

    preds, const = component_predictors()
    out = None
    for c in COMPONENTS:
        g = preds[c].compute(season)["games"]
        g = g if upto else g.filter(pl.col("season") == season)
        g = g.select("game_id", pl.col("mu_home").alias(f"h_{c}"), pl.col("mu_away").alias(f"a_{c}"))
        out = g if out is None else out.join(g, on="game_id")
    for c in COMPONENTS:
        out = out.with_columns(to_native(pl.col(f"h_{c}"), c, const).alias(f"h_{c}"), to_native(pl.col(f"a_{c}"), c, const).alias(f"a_{c}"))
    return out


def simulate_season(season: int, pbp: pl.DataFrame, n_sim: int = 500, workers: int = 10, seed: int = 0, sched: pl.DataFrame | None = None) -> pl.DataFrame:
    M = dv.fit(pbp, season - 1)
    ref = league_ref(M)
    starts = fit_starts(pbp, season - 1)
    nonoff = nonoff_rate(M, season - 1, sched)
    from nflml.backtest.bayes_eval import component_predictors

    _, const = component_predictors(("drives",))
    lpr = const["pass_rate"]["m"]
    off = const["drives"]["m"] - M.drives_per_game      # observed drives include end-of-half possessions that the drive model leaves out
    cf = component_frame(season, None)
    jobs = []
    for r in cf.iter_rows(named=True):
        kh = knobs_from({c: r[f"h_{c}"] for c in COMPONENTS}, ref, lpr, off)
        ka = knobs_from({c: r[f"a_{c}"] for c in COMPONENTS}, ref, lpr, off)
        jobs.append((r["game_id"], kh, ka, n_sim, seed + zlib_hash(r["game_id"])))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(M, starts, nonoff)) as ex:
        rows = list(ex.map(_chunk, jobs, chunksize=4))
    return pl.DataFrame(rows)


def zlib_hash(s: str) -> int:
    import zlib

    return zlib.crc32(s.encode()) % 1_000_000


def game_sim_predictor(pbp: pl.DataFrame, n_sim: int = 500, workers: int = 10, cache_dir=None):
    """Interface of the games harness: (train, test) -> p_home, mu/sd margin and total. Seasons are simulated once and cached on disk."""
    from nflml.config import settings

    cache_dir = cache_dir or settings.data_dir / "runs" / "game_sim_v2"
    store = {}

    def compute(s: int) -> pl.DataFrame:
        f = cache_dir / f"sim_{s}_n{n_sim}.parquet"
        if f.exists():
            return pl.read_parquet(f)
        cache_dir.mkdir(parents=True, exist_ok=True)
        df = simulate_season(s, pbp, n_sim=n_sim, workers=workers)
        df.write_parquet(f)
        return df

    def predict(train: pl.DataFrame, test: pl.DataFrame) -> pl.DataFrame:
        s = int(test["season"].max())
        if s not in store:
            store[s] = compute(s)
        t = test.select("game_id").join(store[s], on="game_id", how="left")
        return t.select("p_home", "mu_margin", "sd_margin", "mu_total", "sd_total")
    predict.compute = compute
    return predict
