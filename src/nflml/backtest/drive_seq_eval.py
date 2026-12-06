"""Walk-forward evaluation of drive-outcome predictors at every snap (see models/drive_seq.py): empirical simulator, Markov MLP, history GRU.

For test season s the networks train on drives of seasons up to s-1 (three seeds, averaged, equal fixed configuration, no tuning) and the empirical simulator
uses the drive model fitted through s-1. Every probability vector gets the same floor. The simulator is Monte Carlo, so it is scored on a fixed random subsample
of held-out snaps; the networks are also scored on all snaps.
"""
import json

import numpy as np
import polars as pl

from nflml import drive as dv
from nflml.backtest.play_eval import OUT
from nflml.models import drive_seq as ds

CFG = dict(width=64, dropout=0.1, wd=1e-3, lr=2e-3, epochs=6)


def _logp(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.log(ds.floored(p)[np.arange(len(y)), y])


def run_season(pbp, s: int, n_sub: int = 2500, seeds: int = 3, seed: int = 0) -> dict:
    from nflml.game_sim import component_frame

    S = ds.build_samples(pbp, component_frame(s, upto=True))
    season = S.meta["season"].to_numpy()
    train, test = ds.subset(S, season <= s - 1), ds.subset(S, season == s)
    out = {}
    probs = {}
    for kind in ("mlp", "gru"):
        ps = [ds.predict_net(ds.fit_net(train, kind, CFG, seed=k), test) for k in range(seeds)]
        probs[kind] = np.mean(ps, 0)
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(len(test.y), size=min(n_sub, len(test.y)), replace=False))
    M = dv.fit(pbp, s - 1)
    probs["empirical"] = np.zeros_like(probs["mlp"])
    probs["empirical"][sub] = ds.empirical_probs(M, test.meta[sub.tolist()])
    k = test.meta["k"].to_numpy()
    bucket = np.digitize(k, [1, 3, 6])           # 0: start, 1: after 1-2 plays, 2: 3-5, 3: 6+
    lp = {n: _logp(p, test.y) for n, p in probs.items()}
    out["n_test"], out["n_sub"] = int(len(test.y)), int(len(sub))
    out["all_snaps"] = {n: float(lp[n].mean()) for n in ("mlp", "gru")}
    out["subsample"] = {n: float(lp[n][sub].mean()) for n in lp}
    out["by_k_all"] = {n: [float(lp[n][bucket == b].mean()) for b in range(4)] for n in ("mlp", "gru")}
    out["by_k_sub"] = {n: [float(lp[n][sub][bucket[sub] == b].mean()) for b in range(4)] for n in lp}
    frame = test.meta.select("game_id").with_columns(*(pl.Series(n, lp[n]) for n in ("mlp", "gru", "empirical")), pl.Series("sub", np.isin(np.arange(len(test.y)), sub)))
    return {"summary": out, "scores": frame}


def paired(frame: pl.DataFrame, a: str, b: str, sub_only: bool, n_boot: int = 2000, seed: int = 0) -> dict:
    f = frame.filter(pl.col("sub")) if sub_only else frame
    g = f.group_by("game_id").agg((pl.col(a) - pl.col(b)).sum().alias("s"), pl.len().alias("n"))
    s, n = g["s"].to_numpy(), g["n"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(s), (n_boot, len(s)))
    boot = s[idx].sum(1) / n[idx].sum(1)
    return {"mean_diff": float(s.sum() / n.sum()), "ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], "n": int(n.sum())}


def run(seasons: list[int], tag: str) -> dict:
    from nflml.data.pbp import load_pbp

    pbp = load_pbp()
    res = {s: run_season(pbp, s) for s in seasons}
    frame = pl.concat([r["scores"] for r in res.values()])
    out = {"per_season": {s: r["summary"] for s, r in res.items()},
           "paired_all_snaps": {"gru_minus_mlp": paired(frame, "gru", "mlp", False)},
           "paired_subsample": {f"{a}_minus_{b}": paired(frame, a, b, True) for a, b in (("gru", "mlp"), ("mlp", "empirical"), ("gru", "empirical"))},
           "config": CFG}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"drive_seq_{tag}.json").write_text(json.dumps(out, indent=2, default=float), encoding="utf-8")
    return out


def plugin_check(pbp, s: int, lgbm_cfg: dict, n_sub: int = 2500, n_sim: int = 400, seed: int = 0) -> dict:
    """Drive-level confirmation for the learned play tables: the drive simulator with empirical pools versus with the learned tables, scored on held-out drives
    of season s by the log loss of the drive result from the current state (snap-level subsample and drive starts) and by points per drive."""
    import copy

    from nflml.game_sim import component_frame
    from nflml.models import play_tables as pt

    S = ds.build_samples(pbp, component_frame(s, upto=True))
    test = ds.subset(S, S.meta["season"].to_numpy() == s)
    M = dv.fit(pbp, s - 1)
    M2 = copy.copy(M)
    M2.tables = pt.build(pbp, s, lgbm_cfg, M)
    rng = np.random.default_rng(seed)
    sub = np.sort(rng.choice(len(test.y), size=min(n_sub, len(test.y)), replace=False))
    starts = np.flatnonzero(test.meta["k"].to_numpy() == 0)
    starts = np.sort(rng.choice(starts, size=min(n_sub, len(starts)), replace=False))
    out = {}
    for name, idx in (("snaps", sub), ("drive_starts", starts)):
        meta = test.meta[idx.tolist()]
        y = test.y[idx]
        p_emp = ds.empirical_probs(M, meta, n_sim, seed)
        p_tab = ds.empirical_probs(M2, meta, n_sim, seed)
        le, lt = _logp(p_emp, y), _logp(p_tab, y)
        pts = np.array([dv.PTS[r] for r in dv.RESULTS])
        out[name] = {"n": int(len(idx)), "empirical": float(le.mean()), "tables": float(lt.mean()), "tables_minus_empirical": float((lt - le).mean()),
                     "points_per_drive": {"actual": float(pts[y].mean()), "empirical": float((p_emp @ pts).mean()), "tables": float((p_tab @ pts).mean())},
                     "result_share": {"actual": np.bincount(y, minlength=6).tolist(), "empirical": (p_emp.mean(0) * len(y)).round(0).tolist(), "tables": (p_tab.mean(0) * len(y)).round(0).tolist()}}
        g = pl.DataFrame({"game_id": meta["game_id"], "d": lt - le}).group_by("game_id").agg(pl.col("d").sum().alias("s"), pl.len().alias("n"))
        sg, ng = g["s"].to_numpy(), g["n"].to_numpy()
        ix = np.random.default_rng(1).integers(0, len(sg), (2000, len(sg)))
        b = sg[ix].sum(1) / ng[ix].sum(1)
        out[name]["ci95"] = [float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))]
    return out
