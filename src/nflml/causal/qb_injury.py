"""Staggered difference-in-differences: what a starting quarterback's absence does to his team's pass catchers (chunk 9).

Plan fixed in docs/PLAN_V2.md before any result. Unit = team-season, time = the team's game number. A team is treated at game g when the quarterback who threw
the most passes in its previous three games throws none (first such game, g in 5..13). Controls are team-seasons with no such absence through game g+4. The
treated cohort of pass catchers is the team's three top target-getters in games g-4 to g-1 (the same rule applied to control teams). Outcomes are the cohort's
PPR points and targets and the team's passing yards. The estimator is the Callaway and Sant'Anna (2021) ATT(g,t) with the not-yet-treated comparison and no
covariates, base game g-1, aggregated to event time with group-size weights; intervals come from a team-season bootstrap.
"""
import numpy as np
import polars as pl

from nflml.backtest.dataset import _raw

REL = list(range(-4, 5))
G_RANGE = range(5, 14)


def panel(first: int = 2016, last: int = 2025) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(player-game rows, team-game rows with game number, starter and absence flag) for regular seasons."""
    ps = _raw("player_stats").filter((pl.col("season_type") == "REG") & (pl.col("season") >= first) & (pl.col("season") <= last))
    ps = ps.select("season", "week", "team", "player_id", "position", "attempts", "targets", "fantasy_points_ppr", "passing_yards")
    games = ps.group_by("season", "team", "week").agg(pl.col("passing_yards").sum().alias("pass_yards")).sort("season", "team", "week").with_columns(
        pl.col("week").rank("ordinal").over("season", "team").alias("game"))
    qb = ps.filter(pl.col("position") == "QB").group_by("season", "team", "week", "player_id").agg(pl.col("attempts").sum().alias("att"))
    qb = qb.join(games.select("season", "team", "week", "game"), on=["season", "team", "week"])
    # starter before game t: QB with the most attempts in the previous three games
    rows = []
    for (s, t), g in qb.group_by(["season", "team"]):
        by = {}
        for r in g.iter_rows(named=True):
            by.setdefault(r["game"], {})[r["player_id"]] = r["att"]
        for game in range(4, max(by) + 1 if by else 0):
            tot: dict = {}
            for p in (game - 3, game - 2, game - 1):
                for pid, a in by.get(p, {}).items():
                    tot[pid] = tot.get(pid, 0) + a
            if not tot:
                continue
            starter = max(tot, key=tot.get)
            rows.append((s, t, game, starter, by.get(game, {}).get(starter, 0) == 0 and game in by))
    st = pl.DataFrame(rows, schema=["season", "team", "game", "starter", "absent"], orient="row")
    return ps.join(games.select("season", "team", "week", "game"), on=["season", "team", "week"]), games.join(st, on=["season", "team", "game"], how="left")


def _units(pp: pl.DataFrame, games: pl.DataFrame) -> dict:
    """Per unit: first absence game G (inf if none) and, for each g, the relative-time outcome matrices of the cohort defined at base g-1."""
    # first absence from game 4 on; a unit whose first absence is game 4 matches no group g (5 to 13) and is neither treated nor a control
    first_abs = games.filter(pl.col("absent") & pl.col("game").is_between(4, 16)).group_by("season", "team").agg(pl.col("game").min().alias("G"))
    keys = games.select("season", "team").unique().sort("season", "team")
    Gmap = {(r["season"], r["team"]): r["G"] for r in first_abs.iter_rows(named=True)}
    py = pp.filter(pl.col("position").is_in(["WR", "TE", "RB"]))
    by_unit = {k: g for k, g in py.group_by(["season", "team"])}
    tyards = {k: dict(zip(g["game"], g["pass_yards"])) for k, g in games.group_by(["season", "team"])}
    units = []
    for r in keys.iter_rows(named=True):
        k = (r["season"], r["team"])
        units.append((k, Gmap.get(k, np.inf), by_unit.get(k), tyards.get(k, {})))
    return {"units": units}


def event_matrices(units: list) -> dict:
    """For each g: arrays (n_units, 9, 3) of outcomes [cohort ppr, cohort targets, team pass yards] at relative times -4..4 around g, NaN where undefined; plus G per unit."""
    out = {}
    for g in G_RANGE:
        mats = np.full((len(units), len(REL), 3), np.nan)
        for i, (k, G, df, ty) in enumerate(units):
            if df is None or not (ty.get(g - 1) is not None):
                continue
            base = df.filter(pl.col("game").is_between(g - 4, g - 1)).group_by("player_id").agg(pl.col("targets").sum().alias("t"))
            cohort = base.sort(["t", "player_id"], descending=[True, False]).head(3)["player_id"].to_list()
            if len(cohort) < 3:
                continue
            c = df.filter(pl.col("player_id").is_in(cohort)).group_by("game").agg(pl.col("fantasy_points_ppr").sum().alias("ppr"), pl.col("targets").sum().alias("tg"))
            cd = {r["game"]: (r["ppr"], r["tg"]) for r in c.iter_rows(named=True)}
            for j, e in enumerate(REL):
                t = g + e
                if t in ty:
                    ppr, tg = cd.get(t, (0.0, 0.0))
                    mats[i, j] = (ppr, tg, ty[t])
        out[g] = mats
    return out


def att_event(mats: dict, G: np.ndarray, w: np.ndarray | None = None, base: str = "g-1") -> np.ndarray:
    """Event-time ATT (len(REL), 3), group-size weighted over g, with unit weights w (bootstrap counts).

    base="g-1" (the pre-specified choice): the base period is relative time -1. base="pre" (a post hoc sensitivity analysis added after the pre-trend check failed):
    the base is each unit's mean over relative times -4 to -2, which leaves relative time -1 free to show a dip.
    """
    w = np.ones(len(G)) if w is None else w
    num = np.zeros((len(REL), 3))
    den = np.zeros((len(REL), 3))
    pre = [REL.index(e) for e in (-4, -3, -2)]
    b = REL.index(-1)
    for g, M in mats.items():
        with np.errstate(invalid="ignore"):
            bv = M[:, [b], :] if base == "g-1" else M[:, pre, :].mean(1, keepdims=True)         # NaN propagates: units missing any pre game drop out below
        ok = ~np.isnan(bv[:, 0, :]).any(1) & ~np.isnan(M[:, b, :]).any(1)
        if base == "pre":
            ok &= ~np.isnan(M[:, pre, :]).any((1, 2))
        treated = ok & (G == g)
        ctrl = ok & (G > g + 4)
        wt, wc = w[treated].sum(), w[ctrl].sum()
        if wt == 0 or wc == 0:
            continue
        diff = M - bv                                                # (n, 9, 3)
        for j in range(len(REL)):
            if base == "g-1" and j == b:
                continue
            valid = ~np.isnan(diff[:, j, :])
            for o in range(3):
                vt, vc = treated & valid[:, o], ctrl & valid[:, o]
                if w[vt].sum() == 0 or w[vc].sum() == 0:
                    continue
                att = (diff[vt, j, o] * w[vt]).sum() / w[vt].sum() - (diff[vc, j, o] * w[vc]).sum() / w[vc].sum()
                num[j, o] += att * wt
                den[j, o] += wt
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def analyze(first: int = 2016, last: int = 2025, n_boot: int = 500, seed: int = 0) -> dict:
    pp, games = panel(first, last)
    U = _units(pp, games)["units"]
    G = np.array([u[1] for u in U], float)
    mats = event_matrices(U)
    names = ["cohort_ppr", "cohort_targets", "team_pass_yards"]
    post = [REL.index(e) for e in range(0, 4)]
    pre = [REL.index(e) for e in (-4, -3, -2)]
    out = {"n_units": len(U), "n_treated_by_g": {g: int(((G == g) & ~np.isnan(m[:, REL.index(-1), :]).any(1)).sum()) for g, m in mats.items()}, "event_time": REL}
    for base in ("g-1", "pre"):
        est = att_event(mats, G, base=base)
        rng = np.random.default_rng(seed)
        boots = np.stack([att_event(mats, G, np.bincount(rng.integers(0, len(U), len(U)), minlength=len(U)).astype(float), base=base) for _ in range(n_boot)])
        res = {}
        for o, nme in enumerate(names):
            e, bt = est[:, o], boots[:, :, o]
            ci = lambda v: [float(np.nanquantile(v, 0.025)), float(np.nanquantile(v, 0.975))]
            post_est, post_b = np.nanmean(e[post]), np.nanmean(bt[:, post], 1)
            res[nme] = {
                "event_study": [{"e": REL[j], "att": None if np.isnan(e[j]) else float(e[j]), "ci95": None if np.isnan(e[j]) else ci(bt[:, j])} for j in range(len(REL))],
                "post_mean_0_3": {"att": float(post_est), "ci95": ci(post_b)}}
            if base == "g-1":
                pre_est, pre_b = np.nanmean(e[pre]), np.nanmean(bt[:, pre], 1)
                res[nme]["pre_mean_m4_m2"] = {"att": float(pre_est), "ci95": ci(pre_b)}
        out["primary_base_g_minus_1" if base == "g-1" else "post_hoc_base_pre_mean"] = res
    return out
