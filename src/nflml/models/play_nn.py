"""Play-outcome models on the factorization of the drive simulator, for an honest comparison of the empirical tables, LightGBM and a neural network.

Heads (mirroring `drive.sim_drive`):
  call     P(pass), pass meaning a dropback (sacks included)
  outcome  P(sack, interception, completion, incompletion | pass)
  comp     P(yards bin | completion)
  run      P(yards bin | run)
Yards are clipped to [YMIN, YMAX] and classified, so every model gives a full probability mass function and can be scored with log loss and the ranked
probability score. Features are sim-compatible only: down, yards to go, yards to goal, home flag and the offense's seven pre-game component predictions
(`backtest/components.py`); no win probability, EPA, outcome or post-snap field. Every model's pmf is mixed with the same small uniform floor.
"""
from dataclasses import dataclass

import numpy as np
import polars as pl

from nflml import drive as dv

YMIN, YMAX = -5, 40
NY = YMAX - YMIN + 1
FLOOR = 1e-3
CTX = ["down", "ytg", "yl", "home", "goal_to_go"]
COMPS = ["pass_ypd", "rush_ypc", "sack_rate", "int_rate", "fum_rate", "pass_rate", "drives"]
FEATURES = {"ctx": CTX, "full": CTX + [f"o_{c}" for c in COMPS]}
FORBIDDEN = {"wp", "epa", "success", "first_down", "yards_gained", "air_yards", "cpoe", "qb_dropback", "complete_pass", "interception", "sack", "touchdown", "fumble_lost"}
OUTCOMES = ("sack", "int", "comp", "inc")


def ybin(y) -> np.ndarray:
    return (np.clip(np.asarray(y), YMIN, YMAX) - YMIN).astype(int)


def play_table(pbp: pl.DataFrame, frame: pl.DataFrame, first: int = 2016) -> pl.DataFrame:
    """Scrimmage plays with sim-compatible features and head targets. `frame` is game_sim.component_frame(season, upto=True)."""
    d = pbp.filter((pl.col("season_type") == "REG") & (pl.col("season") >= first) & pl.col("posteam").is_not_null() & pl.col("play_type").is_in(["pass", "run"])
                   & pl.col("down").is_not_null() & (pl.col("two_point_attempt").fill_null(0) != 1) & pl.col("yards_gained").is_not_null() & pl.col("posteam_type").is_not_null())
    d = d.join(frame, on="game_id", how="inner", maintain_order="left")
    home = pl.col("posteam_type") == "home"
    feats = {f"o_{c}": pl.when(home).then(pl.col(f"h_{c}")).otherwise(pl.col(f"a_{c}")).alias(f"o_{c}") for c in COMPS}
    out = d.select("game_id", "season", "week", "fixed_drive", "posteam", pl.col("fixed_drive_result").alias("res"), pl.col("down").cast(pl.Int32), pl.col("ydstogo").clip(1, 30).cast(pl.Int32).alias("ytg"),
                   pl.col("yardline_100").cast(pl.Int32).alias("yl"), home.cast(pl.Int32).alias("home"), (pl.col("ydstogo") >= pl.col("yardline_100")).cast(pl.Int32).alias("goal_to_go"),
                   *feats.values(), (pl.col("play_type") == "pass").cast(pl.Int32).alias("is_pass"),
                   pl.when(pl.col("sack").fill_null(0) == 1).then(0).when(pl.col("interception").fill_null(0) == 1).then(1).when(pl.col("complete_pass").fill_null(0) == 1).then(2)
                   .otherwise(3).alias("outcome"), pl.col("yards_gained").alias("yards"))
    assert not (set(out.columns) & FORBIDDEN)
    return out


@dataclass
class Heads:
    """Probabilities for each play: call (n,), outcome (n,4), comp (n,NY), run (n,NY)."""
    call: np.ndarray
    outcome: np.ndarray
    comp: np.ndarray
    run: np.ndarray


def floor(p: np.ndarray) -> np.ndarray:
    k = p.shape[-1] if p.ndim > 1 else 2
    return (1 - FLOOR) * p + FLOOR / k


def empirical_heads(M: dv.DriveModel, t: pl.DataFrame) -> Heads:
    """The drive model's own tables as pmfs, looked up the way `sim_drive` looks them up."""
    n = t.height
    down, ytg, yl = t["down"].to_numpy(), t["ytg"].to_numpy(), t["yl"].to_numpy()
    call, out = np.zeros(n), np.zeros((n, 4))
    comp, run = np.zeros((n, NY)), np.zeros((n, NY))
    cache = {}

    def pmf(vals):
        h = np.bincount(ybin(vals), minlength=NY).astype(float)
        return h / h.sum()
    for i in range(n):
        d, y, l = int(down[i]), int(ytg[i]), int(yl[i])
        yc, rz, dg, zn = dv.ytg_cls(y), l <= 20, (0 if d == 1 else 1 if d == 2 else 2), dv.zone(l)
        key = (d, yc, rz, zn)
        if key not in cache:
            sk, it, cp = dv._get(M.pass_outcome, dg, yc, rz, (.07, .025, .6))
            cache[key] = (M.pass_p.get((d, yc, zn), M.league_pass), np.array([sk, it, cp, max(1 - sk - it - cp, 0.0)]),
                          pmf([y_ for _, y_ in dv._get(M.comp_pool, dg, yc, rz)]), pmf(dv._get(M.run_pool, dg, yc, rz)))
        call[i], out[i], comp[i], run[i] = cache[key]
    out = out / out.sum(1, keepdims=True)
    return Heads(call, out, comp, run)


def log_scores(h: Heads, t: pl.DataFrame) -> dict:
    """Per-play log probability of the realized outcome under each head (nan where the head does not apply) and the full-play score."""
    n = t.height
    isp, oc, y = t["is_pass"].to_numpy().astype(bool), t["outcome"].to_numpy(), ybin(t["yards"].to_numpy())
    c = np.clip(h.call, 1e-6, 1 - 1e-6)
    p_call = np.where(isp, c, 1 - c)
    call = np.log((1 - FLOOR) * p_call + FLOOR / 2)
    outcome = np.full(n, np.nan)
    outcome[isp] = np.log(floor(h.outcome[isp])[np.arange(isp.sum()), oc[isp]])
    comp_m = isp & (oc == 2)
    comp = np.full(n, np.nan)
    comp[comp_m] = np.log(floor(h.comp[comp_m])[np.arange(comp_m.sum()), y[comp_m]])
    run = np.full(n, np.nan)
    run[~isp] = np.log(floor(h.run[~isp])[np.arange((~isp).sum()), y[~isp]])
    full = call + np.nan_to_num(outcome) + np.nan_to_num(comp) + np.nan_to_num(run)
    return {"call": call, "outcome": outcome, "comp": comp, "run": run, "full": full}


def rps(p: np.ndarray, y: np.ndarray) -> float:
    """Ranked probability score of a pmf over ordered bins (lower is better), averaged over rows."""
    cum = np.cumsum(floor(p), 1)
    obs = (np.arange(p.shape[1])[None, :] >= y[:, None]).astype(float)
    return float(((cum - obs) ** 2).sum(1).mean() / (p.shape[1] - 1))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def temper(p: np.ndarray, T: float) -> np.ndarray:
    """Temperature scaling of a pmf (power 1/T, renormalized); T = 1 leaves it unchanged."""
    q = np.clip(p, 1e-12, 1) ** (1.0 / T)
    return q / q.sum(-1, keepdims=True)


def fit_temperature(p: np.ndarray, y: np.ndarray, binary: bool = False) -> float:
    """Temperature minimizing log loss on the calibration season."""
    from scipy.optimize import minimize_scalar

    def nll(logT):
        T = np.exp(logT)
        if binary:
            q = temper(np.stack([1 - p, p], 1), T)[:, 1]
            q = np.clip(q, 1e-9, 1 - 1e-9)
            return -(y * np.log(q) + (1 - y) * np.log(1 - q)).mean()
        q = temper(p, T)
        return -np.log(np.clip(q[np.arange(len(y)), y], 1e-12, 1)).mean()
    return float(np.exp(minimize_scalar(nll, bounds=(-1.5, 1.5), method="bounded").x))


# ---------------------------------------------------------------- learned models
def _xy(t: pl.DataFrame, cols: list[str]):
    return t.select(cols).to_numpy().astype(np.float64)


def _masks(t: pl.DataFrame):
    isp, oc = t["is_pass"].to_numpy().astype(bool), t["outcome"].to_numpy()
    return isp, isp & (oc == 2)


def fit_lgbm(train: pl.DataFrame, cols: list[str], params: dict, seed: int = 0):
    import lightgbm as lgb

    X = _xy(train, cols)
    isp, comp_m = _masks(train)
    y, oc, ybins = train["is_pass"].to_numpy(), train["outcome"].to_numpy(), ybin(train["yards"].to_numpy())
    base = dict(n_estimators=params["n"], learning_rate=params["lr"], num_leaves=params["leaves"], min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.9, reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=6)
    models = {"call": lgb.LGBMClassifier(objective="binary", **base).fit(X, y),
              "outcome": lgb.LGBMClassifier(objective="multiclass", **base).fit(X[isp], oc[isp]),
              "comp": lgb.LGBMClassifier(objective="multiclass", **base).fit(X[comp_m], ybins[comp_m]),
              "run": lgb.LGBMClassifier(objective="multiclass", **base).fit(X[~isp], ybins[~isp])}
    return models


def _full(proba: np.ndarray, classes: np.ndarray, k: int) -> np.ndarray:
    out = np.zeros((proba.shape[0], k))
    out[:, classes] = proba
    return out


def predict_lgbm(models, t: pl.DataFrame, cols: list[str]) -> Heads:
    X = _xy(t, cols)
    return Heads(models["call"].predict_proba(X)[:, 1], _full(models["outcome"].predict_proba(X), models["outcome"].classes_, 4),
                 _full(models["comp"].predict_proba(X), models["comp"].classes_, NY), _full(models["run"].predict_proba(X), models["run"].classes_, NY))


def fit_nn(train: pl.DataFrame, cols: list[str], params: dict, seed: int = 0):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(6)
    X = _xy(train, cols)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    isp, comp_m = _masks(train)
    call = torch.tensor(train["is_pass"].to_numpy(), dtype=torch.float32)
    oc = torch.tensor(train["outcome"].to_numpy(), dtype=torch.long)
    yb = torch.tensor(ybin(train["yards"].to_numpy()), dtype=torch.long)
    m_isp, m_comp, m_run = (torch.tensor(a) for a in (isp, comp_m, ~isp))
    w, p_drop = params["width"], params["dropout"]
    body = nn.Sequential(nn.Linear(X.shape[1], w), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(w, w), nn.ReLU(), nn.Dropout(p_drop), nn.Linear(w, w), nn.ReLU())
    heads = nn.ModuleDict({"call": nn.Linear(w, 1), "outcome": nn.Linear(w, 4), "comp": nn.Linear(w, NY), "run": nn.Linear(w, NY)})
    net = nn.ModuleDict({"body": body, "heads": heads})
    opt = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["wd"])
    n = len(Xt)
    g = torch.Generator().manual_seed(seed)
    ce, bce = nn.CrossEntropyLoss(reduction="sum"), nn.BCEWithLogitsLoss(reduction="sum")
    for epoch in range(params["epochs"]):
        net.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, 1024):
            ix = perm[i:i + 1024]
            h = net["body"](Xt[ix])
            loss = bce(net["heads"]["call"](h).squeeze(1), call[ix])
            a, b, c = m_isp[ix], m_comp[ix], m_run[ix]
            if a.any():
                loss = loss + ce(net["heads"]["outcome"](h[a]), oc[ix][a])
            if b.any():
                loss = loss + ce(net["heads"]["comp"](h[b]), yb[ix][b])
            if c.any():
                loss = loss + ce(net["heads"]["run"](h[c]), yb[ix][c])
            opt.zero_grad()
            (loss / len(ix)).backward()
            opt.step()
    net.eval()
    return net, (mu, sd)


def predict_nn(member, t: pl.DataFrame, cols: list[str]) -> Heads:
    import torch

    net, (mu, sd) = member
    Xt = torch.tensor((_xy(t, cols) - mu) / sd, dtype=torch.float32)
    with torch.no_grad():
        h = net["body"](Xt)
        return Heads(torch.sigmoid(net["heads"]["call"](h).squeeze(1)).numpy().astype(float), torch.softmax(net["heads"]["outcome"](h), 1).numpy().astype(float),
                     torch.softmax(net["heads"]["comp"](h), 1).numpy().astype(float), torch.softmax(net["heads"]["run"](h), 1).numpy().astype(float))


def average(hs: list) -> Heads:
    return Heads(*(np.mean([getattr(h, f) for h in hs], 0) for f in ("call", "outcome", "comp", "run")))


def calibrate(h_cal: Heads, cal: pl.DataFrame) -> dict:
    isp, comp_m = _masks(cal)
    y, oc, yb = cal["is_pass"].to_numpy(), cal["outcome"].to_numpy(), ybin(cal["yards"].to_numpy())
    return {"call": fit_temperature(h_cal.call, y.astype(float), binary=True), "outcome": fit_temperature(h_cal.outcome[isp], oc[isp]),
            "comp": fit_temperature(h_cal.comp[comp_m], yb[comp_m]), "run": fit_temperature(h_cal.run[~isp], yb[~isp])}


def apply_temperature(h: Heads, T: dict) -> Heads:
    c = temper(np.stack([1 - h.call, h.call], 1), T["call"])[:, 1]
    return Heads(c, temper(h.outcome, T["outcome"]), temper(h.comp, T["comp"]), temper(h.run, T["run"]))
