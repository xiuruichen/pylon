"""Learned play tables for the drive simulator (the `play_model="nn"` path of chunk 6, filled by the best learned family).

The learned play model is evaluated once on a grid of states (down, yards to go up to 30, yards to goal) and stored as arrays, so the simulator keeps its speed:
no model is called per play. The grid uses the context-only features (no team features; team differences still enter through the simulator's knobs), which scored at
least as well as the full feature set on development and validation. The model class is chosen by the protocol in docs/PLAN_V2.md (LightGBM won).
Yards are classified in [YMIN, YMAX]; the top bin is resolved by sampling the empirical long plays of the training seasons, so big plays are not truncated.
"""
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from nflml import drive as dv
from nflml.models import play_nn as pn

YT = 30


@dataclass
class PlayTables:
    call: np.ndarray                                  # (5, YT+1, 100)
    outcome: np.ndarray                               # (5, YT+1, 100, 4) sack, interception, completion, incompletion
    comp: np.ndarray                                  # (5, YT+1, 100, NY) cumulative
    run: np.ndarray
    tail_comp: list = field(default_factory=lambda: [45])
    tail_run: list = field(default_factory=lambda: [45])

    def sample(self, kind: str, down: int, ytg: int, yl: int, rng) -> int:
        cdf = (self.comp if kind == "comp" else self.run)[down, min(ytg, YT), yl]
        b = int(np.searchsorted(cdf, rng.random() * cdf[-1]))
        if b >= pn.NY - 1:
            return int(rng.choice(self.tail_comp if kind == "comp" else self.tail_run))
        return b + pn.YMIN


def build(pbp: pl.DataFrame, season: int, lgbm_cfg: dict, M: dv.DriveModel | None = None) -> PlayTables:
    """Tables for simulating `season`: LightGBM context-only model trained through season-2, temperature fitted on season-1."""
    from nflml.backtest.play_eval import season_tables

    train, cal, _ = season_tables(pbp, season)
    cols = pn.FEATURES["ctx"]
    model = pn.fit_lgbm(train, cols, lgbm_cfg)
    T = pn.calibrate(pn.predict_lgbm(model, cal, cols), cal)
    rows = [(d, y, l, h) for d in range(1, 5) for y in range(1, YT + 1) for l in range(1, 100) for h in (0, 1)]
    g = pl.DataFrame(rows, schema=["down", "ytg", "yl", "home"], orient="row").with_columns((pl.col("ytg") >= pl.col("yl")).cast(pl.Int32).alias("goal_to_go"))
    h = pn.apply_temperature(pn.predict_lgbm(model, g, cols), T)
    shape = (4, YT, 99, 2)
    avg = lambda a: a.reshape(shape + a.shape[1:]).mean(3) if a.ndim > 1 else a.reshape(shape).mean(3)

    def pad(a):
        out = np.zeros((5, YT + 1, 100) + a.shape[3:])
        out[1:, 1:, 1:] = a
        return out
    call, outc, comp, run = pad(avg(h.call)), pad(avg(h.outcome)), pad(avg(h.comp)), pad(avg(h.run))
    M = M or dv.fit(pbp, season - 1)
    tail_c = [y for pool in M.comp_pool.values() for _, y in pool if y > pn.YMAX] or [45]
    tail_r = [y for pool in M.run_pool.values() for y in pool if y > pn.YMAX] or [45]
    return PlayTables(call, outc, np.cumsum(comp, -1), np.cumsum(run, -1), tail_c, tail_r)
