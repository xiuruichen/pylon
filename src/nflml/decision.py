"""Fourth-down decisions by exact dynamic programming on the fitted drive model.

State: (down, yards to go, yards to the opponent end zone). Every ingredient (play-call mix, pass and run yardage pools, sack, interception and fumble rates,
field-goal make curve, punt outcomes) comes from the drive model fitted on past plays. The value of a state is the expected net points of the rest of the
possession, counting the field position the opponent receives:

    V(s) = E[ points scored now - V_opponent(start) ]

so terminal values are 7 - E(kickoff) after a touchdown, 3 - E(kickoff) after a field goal, and -E(opponent start) after a punt, turnover or missed kick, where
E(x) = V(first and 10 at yards-to-goal x). The equations are solved by value iteration. On fourth down the offense picks the best of go, field goal and punt;
on downs one to three it follows the model's play-calling mix.

Not modelled: clock, score and time-dependent risk appetite (this is expected points, not win probability), penalties, defensive returns on interceptions,
two-point tries. Expected points are a proxy for win probability, most reliable when the game is close and not late.
"""
import numpy as np
import polars as pl

from nflml import drive as dv

YMAX = 40          # largest yards-to-go tracked exactly
G_MIN, G_MAX = -25, 99
KICKOFF = 75


def _pdf(values: list, w: float = 1.0) -> dict:
    out: dict = {}
    for v in values:
        out[int(v)] = out.get(int(v), 0.0) + w / len(values)
    return out


def play_outcomes(M: dv.DriveModel, down: int, yc: int, zn: int, rz: bool) -> tuple:
    """Distribution of one scrimmage play: arrays (gain, P(no turnover), P(turnover)) over gain in [G_MIN, G_MAX]. Interceptions end at the line."""
    dg = 0 if down == 1 else 1 if down == 2 else 2
    p_pass = dv.sigmoid(dv.logit(M.pass_p.get((down, yc, zn), M.league_pass)))
    sk, it, cp = dv._get(M.pass_outcome, dg, yc, rz, (.07, .025, .6))
    keep = np.zeros(G_MAX - G_MIN + 1)
    turn = np.zeros_like(keep)

    def add(dist: dict, w: float, fum: float):
        for g, p in dist.items():
            i = int(min(max(g, G_MIN), G_MAX)) - G_MIN
            keep[i] += w * p * (1 - fum)
            turn[i] += w * p * fum

    add(_pdf(M.sack_yards), p_pass * sk, M.fum_sack)
    turn[0 - G_MIN] += p_pass * it                                    # interception at the line
    add(_pdf([y for _, y in dv._get(M.comp_pool, dg, yc, rz)]), p_pass * cp, M.fum_comp)
    keep[0 - G_MIN] += p_pass * max(1 - sk - it - cp, 0.0)             # incomplete
    add(_pdf(dv._get(M.run_pool, dg, yc, rz)), 1 - p_pass, M.fum_run)
    return keep, turn


def punt_pools(pbp: pl.DataFrame, through: int) -> dict:
    """Opponent start (yards to goal) after a punt from yards-to-goal yl, as lists by 10-yard bucket of yl: the first scrimmage snap of the next drive."""
    d = pbp.filter((pl.col("season_type") == "REG") & (pl.col("season") <= through) & pl.col("posteam").is_not_null())
    punts = d.filter((pl.col("play_type") == "punt") & pl.col("yardline_100").is_not_null()).select(
        "game_id", "fixed_drive", pl.col("yardline_100").alias("yl")).unique(["game_id", "fixed_drive"])
    nxt = dv._scrimmage(d).group_by("game_id", "fixed_drive", maintain_order=True).first().select(
        "game_id", (pl.col("fixed_drive") - 1).alias("fixed_drive"), pl.col("yardline_100").alias("opp"))
    j = punts.join(nxt, on=["game_id", "fixed_drive"]).with_columns((pl.col("yl") // 10).alias("b"), pl.col("opp").cast(pl.Int32).clip(1, 99))
    pools = {int(k): g["opp"].to_list() for (k,), g in j.group_by("b") if g.height >= 30}
    pools["all"] = j["opp"].to_list()
    return pools


def solve(M: dv.DriveModel, pools: dict, iters: int = 60, tol: float = 1e-4, fourth: str = "optimal") -> dict:
    """Value iteration (fourth="go" forces going for it on every fourth down, used to check the equations against simulation). Returns V[down, ytg, yl] (down 1-4, ytg 1..YMAX, yl 1..99), the fourth-down action values and the optimal choice."""
    V = np.zeros((5, YMAX + 1, 100))
    Q4 = np.zeros((3, YMAX + 1, 100))           # go, field goal, punt
    outcomes = {}
    for down in (1, 2, 3, 4):
        for yc in range(7):
            for zn in range(4):
                for rz in (False, True):
                    outcomes[(down, yc, zn, rz)] = play_outcomes(M, down, yc, zn, rz)
    gains = np.arange(G_MIN, G_MAX + 1)
    punt_mean = {b: np.array(v) for b, v in pools.items()}

    def E(x: int) -> float:
        x = int(min(max(x, 1), 99))
        return V[1, min(10, x), x]

    for it in range(iters):
        old = V.copy()
        e_kick = E(KICKOFF)
        Eopp = np.array([0.0] + [E(x) for x in range(1, 100)])    # opponent value at yards-to-goal x
        for yl in range(1, 100):
            yc_cache = {}
            for down in (4, 3, 2, 1):
                for ytg in range(1, min(YMAX, yl) + 1) if yl < 10 else range(1, YMAX + 1):
                    ytgc = dv.ytg_cls(ytg)
                    keep, turn = outcomes[(down, ytgc, dv.zone(yl), yl <= 20)]
                    new_yl = np.minimum(yl - gains, 99)
                    td = gains >= yl
                    first = (gains >= ytg) & ~td
                    nxt_ytg = np.clip(ytg - gains, 1, YMAX)
                    if down < 4:
                        cont = V[down + 1, nxt_ytg, np.clip(new_yl, 1, 99)]
                    else:
                        cont = -Eopp[np.clip(100 - new_yl, 1, 99)]
                    fd_val = V[1, np.minimum(10, np.clip(new_yl, 1, 99)), np.clip(new_yl, 1, 99)]
                    keep_val = np.where(td, 7.0 - e_kick, np.where(first, fd_val, cont))
                    turn_val = np.where(td, 7.0 - e_kick, -Eopp[np.clip(100 - new_yl, 1, 99)])
                    go = float((keep * keep_val + turn * turn_val).sum())
                    if down < 4:
                        V[down, ytg, yl] = go
                        continue
                    p_fg = dv.sigmoid(M.fg_a + M.fg_b * (yl + 17))
                    fg = p_fg * (3.0 - e_kick) + (1 - p_fg) * (-Eopp[int(min(93 - yl, 80)) if 93 - yl >= 1 else 1])
                    pool = punt_mean.get(yl // 10, punt_mean["all"])
                    pu = float(-Eopp[np.clip(pool, 1, 99)].mean())
                    Q4[:, ytg, yl] = (go, fg, pu)
                    V[4, ytg, yl] = go if fourth == "go" else max(go, fg if yl <= 62 else -1e9, pu)
        if np.abs(V - old).max() < tol:
            break
    return {"V": V, "Q4": Q4, "iters": it + 1, "kickoff_value": float(E(KICKOFF))}


ACTIONS = ("go", "field_goal", "punt")


def recommend(sol: dict, ytg: int, yl: int) -> dict:
    ytg, yl = int(min(max(ytg, 1), YMAX)), int(min(max(yl, 1), 99))
    q = sol["Q4"][:, ytg, yl].tolist()
    if yl > 62:
        q[1] = float("-inf")
    best = int(np.argmax(q))
    return {"action": ACTIONS[best], "values": dict(zip(ACTIONS, q))}


def value_table(sol: dict) -> dict:
    """JSON-ready fourth-down table for the dashboard: for each yards-to-go (1..20) and yards to goal (1..99), the three expected-points values and the choice."""
    out = {"actions": list(ACTIONS), "ytg": list(range(1, 21)), "yl": list(range(1, 100)), "kickoff_value": sol["kickoff_value"], "q": []}
    for ytg in out["ytg"]:
        row = []
        for yl in out["yl"]:
            q = [round(float(v), 3) if np.isfinite(v) else None for v in recommend(sol, ytg, yl)["values"].values()]
            row.append(q)
        out["q"].append(row)
    return out


# ---------------------------------------------------------------- comparison with real coaches and off-policy evaluation
def fourth_downs(pbp: pl.DataFrame, seasons: list[int] | None = None) -> pl.DataFrame:
    """Real fourth-down decisions in neutral states (win probability 0.2 to 0.8, first three quarters, no kneels or spikes)."""
    d = pbp.filter((pl.col("season_type") == "REG") & (pl.col("down") == 4) & pl.col("ydstogo").is_not_null() & pl.col("yardline_100").is_not_null()
                   & pl.col("play_type").is_in(["pass", "run", "field_goal", "punt"]) & (pl.col("qtr") <= 3) & pl.col("wp").is_between(0.2, 0.8)
                   & (pl.col("qb_kneel").fill_null(0) != 1) & (pl.col("qb_spike").fill_null(0) != 1) & (pl.col("two_point_attempt").fill_null(0) != 1))
    if seasons:
        d = d.filter(pl.col("season").is_in(seasons))
    return d.select("game_id", "season", pl.col("ydstogo").cast(pl.Int32).clip(1, YMAX).alias("ytg"), pl.col("yardline_100").cast(pl.Int32).alias("yl"), "epa",
                    pl.when(pl.col("play_type").is_in(["pass", "run"])).then(0).when(pl.col("play_type") == "field_goal").then(1).otherwise(2).alias("a")).drop_nulls("epa")


def _q_matrix(sol: dict, plays: pl.DataFrame) -> np.ndarray:
    """(n, 3) action values for each play. `sol` is one solution, or a dict season -> solution for a walk-forward policy (each season graded with a policy fitted before it)."""
    ytg, yl = plays["ytg"].to_numpy(), plays["yl"].to_numpy()
    if "Q4" in sol:
        return sol["Q4"][:, ytg, yl].T.copy()
    season = plays["season"].to_numpy()
    q = np.zeros((len(ytg), 3))
    for s, so in sol.items():
        m = season == s
        q[m] = so["Q4"][:, ytg[m], yl[m]].T
    return q


def walk_forward_solutions(pbp: pl.DataFrame, seasons: list[int]) -> dict:
    """For each season s, the drive model fitted through s-1 and its solved fourth-down policy."""
    out = {}
    for s in seasons:
        out[s] = solve(dv.fit(pbp, s - 1), punt_pools(pbp, s - 1), iters=40)
    return out


def policy_comparison(sol: dict, plays: pl.DataFrame) -> dict:
    """How often real coaches agree with the model, and the model's own expected-points gain from following it (a model-based number, not evidence)."""
    ytg, yl, a = plays["ytg"].to_numpy(), plays["yl"].to_numpy(), plays["a"].to_numpy()
    q = _q_matrix(sol, plays)              # (n, 3)
    q[yl > 62, 1] = -np.inf
    rec = q.argmax(1)
    gain = q[np.arange(len(a)), rec] - np.where(np.isfinite(q[np.arange(len(a)), a]), q[np.arange(len(a)), a], q[np.arange(len(a)), rec] - 3.0)
    return {"n": int(len(a)), "agree": float((rec == a).mean()), "coach_go": float((a == 0).mean()), "model_go": float((rec == 0).mean()),
            "model_gain_ep_per_play": float(gain.mean()), "model_gain_when_disagree": float(gain[rec != a].mean()) if (rec != a).any() else 0.0,
            "go_by_ytg": {int(k): {"coach": float((a[ytg == k] == 0).mean()), "model": float((rec[ytg == k] == 0).mean()), "n": int((ytg == k).sum())} for k in (1, 2, 3, 4, 5, 7, 10)}}


def ope_dr(sol: dict, plays: pl.DataFrame, n_boot: int = 1000, seed: int = 0) -> dict:
    """Doubly robust off-policy estimate (Jiang and Li 2016) of the value, in nflverse EPA, of following the model's fourth-down choice.

    Behaviour probabilities and per-action mean EPA come from bins of (distance class, 10-yard field-position bucket), cross-fitted by season so no play informs its
    own nuisance estimates. This adjusts for field position and distance only, NOT for score, time, weather or opponent, so it is a sanity check rather than proof.
    """
    p = plays.with_columns(((pl.col("ytg") <= 2).cast(pl.Int32) + (pl.col("ytg") <= 5).cast(pl.Int32) + (pl.col("ytg") <= 9).cast(pl.Int32)).alias("yb"), (pl.col("yl") // 10).alias("fb"))
    ytg, yl = p["ytg"].to_numpy(), p["yl"].to_numpy()
    q = _q_matrix(sol, p)
    q[yl > 62, 1] = -np.inf
    pi = q.argmax(1)
    a, r, season = p["a"].to_numpy(), p["epa"].to_numpy(), p["season"].to_numpy()
    key = (p["yb"] * 10 + p["fb"]).to_numpy()
    glob = np.array([r[a == k].mean() for k in range(3)])
    dr = np.zeros(len(a))
    mu_pi = np.zeros(len(a))
    for s in np.unique(season):
        te, tr = season == s, season != s
        for b in np.unique(key[te]):
            m_te = te & (key == b)
            m_tr = tr & (key == b)
            n_b = m_tr.sum()
            cnt = np.array([(a[m_tr] == k).sum() for k in range(3)], float)
            mu = (cnt + 1.0) / (n_b + 3.0)                                       # smoothed behaviour policy
            qh = np.array([((r[m_tr & (a == k)].sum() + 5 * glob[k]) / ((a[m_tr] == k).sum() + 5)) for k in range(3)])
            idx = np.flatnonzero(m_te)
            w = np.where(a[idx] == pi[idx], 1.0 / np.maximum(mu[pi[idx]], 0.05), 0.0)
            dr[idx] = qh[pi[idx]] + w * (r[idx] - qh[a[idx]])
            mu_pi[idx] = mu[pi[idx]]
    games = p["game_id"].to_numpy()
    ug, inv = np.unique(games, return_inverse=True)
    sums_dr, sums_r, cnt = np.bincount(inv, dr), np.bincount(inv, r), np.bincount(inv)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        k = rng.integers(0, len(ug), len(ug))
        boot.append((sums_dr[k].sum() - sums_r[k].sum()) / cnt[k].sum())
    w_eff = (a == pi) / np.maximum(mu_pi, 0.05)
    return {"n": int(len(a)), "behavior_value_epa": float(r.mean()), "policy_value_epa_dr": float(dr.mean()), "gain_per_play": float(dr.mean() - r.mean()),
            "gain_ci95": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))], "effective_sample_size": float(w_eff.sum() ** 2 / max((w_eff ** 2).sum(), 1e-9)),
            "share_where_policy_matches_coach": float((a == pi).mean()),
            "overlap_subset": {"rule": "behaviour probability of the model's action at least 0.10", "share": float((mu_pi >= 0.10).mean()),
                               "gain_per_play": float(dr[mu_pi >= 0.10].mean() - r[mu_pi >= 0.10].mean())}}
