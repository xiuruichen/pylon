"""Stages 2 + 3: allocate simulated team opportunity to players, then simulate efficiency.

Accounting identities hold by construction: QB passing yards/TDs derive from receivers' yards/TDs,
team targets and carries are fully allocated (Dirichlet-multinomial, with an 'other' bucket for TEs etc.).
"""
from dataclasses import dataclass, field

import numpy as np
import polars as pl

N_EFF = 8.0    # games of evidence implied by an EWMA (half-life 6) rate
SIGMA_SHOCK = 0.12
K_SHRINK = 10.0  # prior strength (per-game units) for efficiency shrinkage; tuned on 2019-2020


@dataclass
class EngineParams:
    kappa_tgt: float
    kappa_car: float
    catch_pos: dict[str, float]
    ypr_pos: dict[str, float]
    ypc_pos: dict[str, float]
    catch_other: float
    ypr_other: float
    s_rec: float
    s_rush: float
    sack_rate: float
    int_rate: float
    fum_touch: float
    fum_qb_db: float
    pass_td_share: float
    tgt_per_att: float
    tgt_default: dict[str, float]
    car_default: dict[str, float]
    qb_share_samples: np.ndarray = field(default_factory=lambda: np.array([1.0]))  # primary QB's share of team attempts
    td_rate_rec: dict = field(default_factory=dict)      # receiving TDs per target by position (allocation weights)
    td_rate_rush: dict = field(default_factory=dict)     # rushing TDs per carry by position (QB sneaks score more per carry)
    td_rate_rec_other: float = 1.0                        # same for the unlisted bucket (TEs etc.)
    td_rate_rush_other: float = 1.0
    two_pt_points: dict = field(default_factory=dict)    # mean 2-point-conversion fantasy points per player-game, by position


def _solve_kappa(obs: np.ndarray, w: np.ndarray, n: np.ndarray) -> float:
    """E[(s-w)^2 / (w(1-w))] = 1/n + (n-1)/(n(kappa+1)) for a Dirichlet-multinomial share."""
    m = float(np.mean((obs - w) ** 2 / (w * (1 - w))))
    n_ = float(np.mean(n))
    rest = (m - 1 / n_) * n_ / (n_ - 1)
    return float(np.clip(1 / max(rest, 1e-3) - 1, 3, 500))


def fit_engine(players: pl.DataFrame, others: pl.DataFrame, team_tot: pl.DataFrame) -> EngineParams:
    """players: training player-games (with *_prior); others: team other-bucket rows; team_tot: team_stats rows."""
    rec = players.filter(pl.col("position").is_in(["WR", "RB"]))
    pos = lambda df, num, den: {p[0]: float(g[num].sum() / g[den].sum()) for p, g in df.group_by("position")}
    catch_pos, ypr_pos = pos(rec, "receptions", "targets"), pos(rec, "receiving_yards", "receptions")
    ypc_pos = pos(players.filter(pl.col("carries") > 0), "rushing_yards", "carries")
    catch_other = float(others["o_rec"].sum() / others["o_tgt"].sum())
    ypr_other = float(others["o_yds"].sum() / others["o_rec"].sum())

    def shape(df, yds, n, prior_rate_col):
        d = df.filter(pl.col(n) > 0)
        err = (d[yds] - d[n] * d[prior_rate_col]).to_numpy() ** 2
        expect = (d[n] * d[prior_rate_col] ** 2).to_numpy()
        return float(np.clip(expect.mean() / err.mean(), 0.4, 3.0))

    r = rec.drop_nulls(["recyd_pg_prior", "rec_pg_prior"]).with_columns(
        (pl.col("recyd_pg_prior") / pl.col("rec_pg_prior").clip(0.05, None)).alias("_ypr"))
    ru = players.drop_nulls(["rushyd_pg_prior", "car_pg_prior"]).filter(pl.col("car_pg_prior") > 1).with_columns(
        (pl.col("rushyd_pg_prior") / pl.col("car_pg_prior")).alias("_ypc"))
    s_rec, s_rush = shape(r, "receiving_yards", "receptions", "_ypr"), shape(ru, "rushing_yards", "carries", "_ypc")

    w = rec.drop_nulls("tgt_share_prior").filter(pl.col("tgt_share_prior") > 0.05)
    kt = _solve_kappa(w["tgt_share"].to_numpy(), w["tgt_share_prior"].to_numpy().clip(0.01, 0.99), w["t_tgt"].to_numpy())
    wc = players.drop_nulls("carry_share_prior").filter(pl.col("carry_share_prior") > 0.1)
    kc = _solve_kappa(wc["carry_share"].to_numpy(), wc["carry_share_prior"].to_numpy().clip(0.01, 0.99), wc["t_car"].to_numpy())

    qb = players.filter(pl.col("position") == "QB")
    touches = players["targets"].sum() + players["carries"].sum()
    tt = team_tot
    dropbacks = (tt["attempts"] + tt["sacks_suffered"]).sum()
    tdp, tdr = tt["passing_tds"].sum(), tt["rushing_tds"].sum()
    new = players.filter(pl.col("tgt_share_prior").is_null() | pl.col("carry_share_prior").is_null())
    return EngineParams(
        kappa_tgt=kt, kappa_car=kc, catch_pos=catch_pos, ypr_pos=ypr_pos, ypc_pos=ypc_pos,
        catch_other=catch_other, ypr_other=ypr_other, s_rec=s_rec, s_rush=s_rush,
        sack_rate=float(tt["sacks_suffered"].sum() / dropbacks),
        int_rate=float(qb["passing_interceptions"].sum() / qb["attempts"].sum()),
        fum_touch=float((players.filter(pl.col("position") != "QB")["fum_lost"].sum()) / touches),
        fum_qb_db=float(qb["fum_lost"].sum() / dropbacks),
        pass_td_share=float(tdp / (tdp + tdr)),
        tgt_per_att=float(tt['targets'].sum() / tt['attempts'].sum()),
        tgt_default={p: 0.03 if p != "QB" else 0.0 for p in ["WR", "RB", "QB"]},
        car_default={"RB": 0.05, "WR": 0.005, "QB": 0.02},
        qb_share_samples=_primary_qb_shares(players),
        **_td_rates(players, team_tot),
    )


def _td_rates(players: pl.DataFrame, tt: pl.DataFrame) -> dict:
    """Position-specific TD propensities (per touch) and the mean 2-pt points, all from the training window."""
    rec = {p[0]: float(g["receiving_tds"].sum() / max(g["targets"].sum(), 1)) for p, g in players.group_by("position")}
    rush = {p[0]: float(g["rushing_tds"].sum() / max(g["carries"].sum(), 1)) for p, g in players.group_by("position")}
    other_rec = float((tt["receiving_tds"].sum() - players["receiving_tds"].sum()) / max(tt["targets"].sum() - players["targets"].sum(), 1))
    other_rush = float((tt["rushing_tds"].sum() - players["rushing_tds"].sum()) / max(tt["carries"].sum() - players["carries"].sum(), 1))
    two = players.with_columns(((pl.col("passing_2pt_conversions").fill_null(0) + pl.col("rushing_2pt_conversions").fill_null(0)
                                 + pl.col("receiving_2pt_conversions").fill_null(0)) * 2.0).alias("_2pt"))
    return {"td_rate_rec": rec, "td_rate_rush": rush, "td_rate_rec_other": max(other_rec, 1e-4), "td_rate_rush_other": max(other_rush, 1e-4),
            "two_pt_points": {p[0]: float(g["_2pt"].mean()) for p, g in two.group_by("position")}}


def _primary_qb_shares(players: pl.DataFrame) -> np.ndarray:
    """Empirical share of team pass attempts taken by the primary (max-share) QB, from training team-games."""
    m = (players.filter(pl.col("position") == "QB").drop_nulls("att_share")
         .group_by("season", "week", "team").agg(pl.col("att_share").max().alias("m")).filter(pl.col("m") >= 0.5))
    s = np.sort(np.clip(m["m"].to_numpy(), 0.5, 1.0))   # sorted: group_by order is not deterministic, and rng.choice depends on array order
    return s if s.size else np.array([1.0])


def multinomial_rows(n: np.ndarray, P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row-wise multinomial: n (S,), P (S,k) rows sum to 1 -> counts (S,k) summing to n."""
    S, k = P.shape
    out = np.zeros((S, k), dtype=np.int64)
    left = n.astype(np.int64).copy()
    rem = np.ones(S)
    for j in range(k - 1):
        p = np.clip(P[:, j] / np.clip(rem, 1e-12, None), 0, 1)
        out[:, j] = rng.binomial(left, p)
        left = left - out[:, j]
        rem = rem - P[:, j]
    out[:, -1] = left
    return out


def _dirichlet(w: np.ndarray, kappa: float, active: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Dirichlet(kappa*w) restricted to the sims' active players and renormalized (exact by aggregation)."""
    S = active.shape[0]
    g = rng.gamma(np.clip(kappa * w, 1e-3, None)[None, :].repeat(S, 0)) * active
    return g / g.sum(1, keepdims=True)


def _gamma_sum(n: np.ndarray, mean_rate: np.ndarray, shape: float, rng) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    rate = np.broadcast_to(mean_rate, n.shape)
    out = rng.gamma(np.clip(shape * n, 1e-9, None), np.clip(rate, 1e-3, None) / shape)
    return np.where(n > 0, out, 0.0)


def simulate_team(P: EngineParams, rows: pl.DataFrame, oth: dict, dropbacks: np.ndarray, rushes: np.ndarray,
                  tds: np.ndarray, rng: np.random.Generator, oracle: dict | None = None,
                  collect: list | None = None) -> tuple[np.ndarray, np.ndarray]:
    """rows: pre-game roster (QB/RB/WR) with p_active. Returns (PPR samples, active mask), shaped (S, k)."""
    S, k = dropbacks.shape[0], rows.height
    pos = rows["position"].to_list()
    sacks = rng.binomial(dropbacks, P.sack_rate)
    att = dropbacks - sacks
    # pre-game roster: each player is active in a sim with his empirical recent-appearance rate
    active = rng.random((S, k)) < rows["p_active"].to_numpy()[None, :]
    qb_i = [i for i, p in enumerate(pos) if p == "QB"]
    if qb_i:
        none = ~active[:, qb_i].any(1)
        active[none, qb_i[int(np.argmax(rows["p_active"].to_numpy()[qb_i]))]] = True
    lvl = oracle["level"] if oracle else 0
    if lvl >= 2:  # ORACLE (diagnostic only): who actually played
        active = np.tile(oracle["played"], (S, 1))
    act_ext = np.concatenate([active, np.ones((S, 1), dtype=bool)], axis=1)

    # ---- Stage 2: usage ----
    tw = np.array([max(v, 0.0) if v is not None else P.tgt_default[p] for v, p in zip(rows["tgt_share_prior"], pos)])
    tw = np.where(np.array(pos) == "QB", 0.0, tw)
    w_t = np.append(tw, oth["other_tgt_share_prior"]); w_t = w_t / w_t.sum()
    tgt_total = rng.binomial(att, min(P.tgt_per_att, 1.0))
    tgt = multinomial_rows(tgt_total, _dirichlet(w_t, P.kappa_tgt, act_ext, rng), rng)       # (S, k+1)
    cw = np.array([max(v, 0.0) if v is not None else P.car_default[p] for v, p in zip(rows["carry_share_prior"], pos)])
    w_c = np.append(cw, oth["other_car_share_prior"]); w_c = w_c / w_c.sum()
    car = multinomial_rows(rushes, _dirichlet(w_c, P.kappa_car, act_ext, rng), rng)
    if lvl >= 3:  # ORACLE: realized usage (targets, carries)
        tgt = np.tile(oracle["tgt"], (S, 1)).astype(np.int64)
        car = np.tile(oracle["car"], (S, 1)).astype(np.int64)

    # ---- Stage 3: efficiency (shared team shock couples all players of the offense) ----
    shock = np.exp(SIGMA_SHOCK * rng.standard_normal(S) - SIGMA_SHOCK**2 / 2)[:, None]
    def shrunk(num, den, pos_rate, kk, n_eff=None):
        n_eff = N_EFF if n_eff is None else n_eff
        return (np.nan_to_num(num) * n_eff + kk * pos_rate) / (np.nan_to_num(den) * n_eff + kk)
    ar = lambda col: np.array([np.nan if v is None else v for v in rows[col]], dtype=float)
    catch = np.array([P.catch_pos.get(p, 0.6) for p in pos])
    ypr = np.array([P.ypr_pos.get(p, 8.0) for p in pos])
    ypc = np.array([P.ypc_pos.get(p, 4.3) for p in pos])
    catch = np.clip(shrunk(ar("rec_pg_prior"), ar("tgt_pg_prior"), catch, K_SHRINK), 0.3, 0.9)
    ypr = shrunk(ar("recyd_pg_prior"), ar("rec_pg_prior"), ypr, K_SHRINK)
    ypc = shrunk(ar("rushyd_pg_prior"), ar("car_pg_prior"), ypc, K_SHRINK)

    rec = rng.binomial(tgt[:, :k], catch[None, :])
    rec_o = rng.binomial(tgt[:, k], P.catch_other)
    recyd = _gamma_sum(rec, ypr[None, :] * shock, P.s_rec, rng)
    recyd_o = _gamma_sum(rec_o, np.array(P.ypr_other) * shock[:, 0], P.s_rec, rng)
    rushyd = _gamma_sum(car[:, :k], ypc[None, :] * shock, P.s_rush, rng)
    if lvl >= 4:  # ORACLE: realized receptions and yards
        rec = np.tile(oracle["rec"], (S, 1)).astype(np.int64)
        recyd = np.tile(oracle["recyd"], (S, 1))
        recyd_o = np.full(S, oracle["recyd_o"], dtype=float)
        rushyd = np.tile(oracle["rushyd"], (S, 1))

    # ---- touchdowns & identities ----
    t_pass = rng.binomial(tds, P.pass_td_share)
    t_rush = tds - t_pass
    # TD allocation: touches x position-specific TD propensity (QB sneaks, TEs near the goal line); neutral if rates unknown
    r_rec = np.array([P.td_rate_rec.get(p, 1.0) for p in pos] + [P.td_rate_rec_other]) + 1e-9
    r_rush = np.array([P.td_rate_rush.get(p, 1.0) for p in pos] + [P.td_rate_rush_other]) + 1e-9
    wp = (tgt + 1e-9) * r_rec[None, :]
    rec_td = multinomial_rows(t_pass, wp / wp.sum(1, keepdims=True), rng)[:, :k]
    wr = (car + 1e-9) * r_rush[None, :]
    rush_td = multinomial_rows(t_rush, wr / wr.sum(1, keepdims=True), rng)[:, :k]

    # ---- QB passing is DERIVED from receivers ----
    pass_yds_team = recyd.sum(1) + recyd_o
    qb_idx = [i for i, p in enumerate(pos) if p == "QB"]
    pass_yd = np.zeros((S, k)); pass_td = np.zeros((S, k)); ints = np.zeros((S, k)); fum_qb = np.zeros((S, k))
    if qb_idx:
        qw = np.array([max(v, 0.0) if v is not None else 0.3 for v in (rows["att_share_prior"][i] for i in qb_idx)])
        # The highest-prior ACTIVE QB is the primary passer. When others are also active he keeps an empirically
        # distributed share (training-data starter shares, mostly ~100%); the rest is split among the others by prior.
        nq, w = len(qb_idx), qw + 1e-6
        act_q = active[:, qb_idx]
        prim = np.argmax(np.where(act_q, w[None, :], -1.0), axis=1)
        is_prim = np.arange(nq)[None, :] == prim[:, None]
        n_act = act_q.sum(1)
        share = np.where(n_act > 1, rng.choice(P.qb_share_samples, size=S), 1.0)
        wo = np.where(act_q & ~is_prim, w[None, :], 0.0)
        wo_sum = wo.sum(1, keepdims=True)
        Q = is_prim * share[:, None] + (1 - share)[:, None] * np.where(wo_sum > 0, wo / np.where(wo_sum > 0, wo_sum, 1.0), 0.0)
        Q = Q / Q.sum(1, keepdims=True)
        frac = Q
        att_qb = att[:, None] * Q
        td_qb = multinomial_rows(t_pass, Q, rng) if nq > 1 else t_pass[:, None]
        for j, i in enumerate(qb_idx):
            pass_yd[:, i] = pass_yds_team * frac[:, j]
            pass_td[:, i] = td_qb[:, j]
            ints[:, i] = rng.poisson(P.int_rate * att_qb[:, j])
            fum_qb[:, i] = rng.poisson(P.fum_qb_db * dropbacks * frac[:, j])
    is_qb = np.array([p == 'QB' for p in pos])[None, :]
    fum = rng.poisson(P.fum_touch * np.where(is_qb, 0, tgt[:, :k] + car[:, :k])) + fum_qb

    two_pt = np.array([P.two_pt_points.get(p, 0.0) for p in pos])[None, :]   # 2-pt conversions: expected value, not simulated
    ppr = (0.04 * pass_yd + 4 * pass_td - 2 * ints + 0.1 * (rushyd + recyd) + 6 * (rush_td + rec_td) + rec - 2 * fum + two_pt)
    if collect is not None:  # diagnostics only: per-component simulated values, zero when inactive
        collect.append({n: (v * active).astype(np.float32) for n, v in
                        {"pass_yd": pass_yd, "pass_td": pass_td, "ints": ints, "rush_yd": rushyd, "rush_td": rush_td,
                         "rec_yd": recyd, "rec_td": rec_td, "rec": rec, "fum": fum, "tgt": tgt[:, :k], "carries": car[:, :k]}.items()})
        collect[-1].update({"team_att": att.astype(np.float32), "team_pass_yd": pass_yds_team.astype(np.float32),
                            "team_comp": (rec.sum(1) + rec_o).astype(np.float32), "team_pass_td": t_pass.astype(np.float32),
                            "team_rush": rushes.astype(np.float32), "team_rush_yd": rushyd.sum(1).astype(np.float32)})
    return (ppr * active).astype(np.float32), active
