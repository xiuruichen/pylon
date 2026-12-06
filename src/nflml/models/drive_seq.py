"""Does the history of a drive matter beyond its current state? (chunk 6.2)

A drive-outcome model is scored at every snap: given the plays so far and the current down, distance and field position, what is the distribution of the
drive's final result (touchdown, field goal, missed field goal, punt, turnover, downs)? Three predictors are compared on held-out drives:
  empirical  the drive simulator started from the current state (Monte Carlo, `sim_drive(start, down0, ytg0)`), the incumbent Markov model
  mlp        a neural net on the current state and the offense's pre-game component predictions (also Markov)
  gru        a recurrent net on the full play history so far plus the same state features
GRU minus MLP measures whether history carries information beyond the Markov state; MLP minus empirical measures what learning and team features add.
End-of-half drives and safeties are excluded, as in the drive model.
"""
from dataclasses import dataclass

import numpy as np
import polars as pl

from nflml import drive as dv
from nflml.models import play_nn as pn

RES = dv.RESULTS
MAXLEN = 14
HF = 5                     # per-play history features
SF = pn.FEATURES["full"]   # state features: down, ytg, yl, home, goal_to_go, seven component predictions


@dataclass
class Samples:
    state: np.ndarray      # (N, len(SF))
    hist: np.ndarray       # (N, MAXLEN, HF)
    length: np.ndarray     # (N,) plays so far
    y: np.ndarray          # (N,) result index
    meta: pl.DataFrame     # game_id, season, week, k


def build_samples(pbp: pl.DataFrame, frame: pl.DataFrame, first: int = 2016) -> Samples:
    t = pn.play_table(pbp, frame, first)
    t = t.filter(pl.col("res").is_not_null()).with_columns(pl.col("res").replace_strict(dv.ACTUAL_MAP, default=None).alias("label")).filter(pl.col("label").is_not_null())
    state = t.select(SF).to_numpy().astype(np.float32)
    hist_f = np.stack([t["down"].to_numpy() / 4.0, t["ytg"].to_numpy() / 10.0, t["yl"].to_numpy() / 100.0, np.clip(t["yards"].to_numpy(), -10, 40) / 10.0,
                       t["is_pass"].to_numpy()], 1).astype(np.float32)
    label = np.array([RES.index(x) for x in t["label"].to_list()])
    keys = (t["game_id"] + "|" + t["fixed_drive"].cast(pl.Utf8) + "|" + t["posteam"]).to_numpy()
    n = t.height
    hist = np.zeros((n, MAXLEN, HF), np.float32)
    length = np.zeros(n, int)
    k_of = np.zeros(n, int)
    start = 0
    for i in range(1, n + 1):
        if i == n or keys[i] != keys[start]:
            for j in range(start, i):
                k = j - start
                k_of[j] = k
                m = min(k, MAXLEN)
                if m:
                    hist[j, :m] = hist_f[j - m:j]
                length[j] = m
            start = i
    meta = t.select("game_id", "season", "week").with_columns(pl.Series("k", k_of), pl.Series("down", t["down"]), pl.Series("ytg", t["ytg"]), pl.Series("yl", t["yl"]))
    return Samples(state, hist, length, label, meta)


def subset(s: Samples, mask: np.ndarray) -> Samples:
    return Samples(s.state[mask], s.hist[mask], s.length[mask], s.y[mask], s.meta.filter(pl.Series(mask)))


def fit_net(train: Samples, kind: str, params: dict, seed: int = 0):
    import torch
    from torch import nn

    torch.manual_seed(seed)
    torch.set_num_threads(6)
    mu, sd = train.state.mean(0), train.state.std(0) + 1e-6
    Xs = torch.tensor((train.state - mu) / sd)
    H = torch.tensor(train.hist)
    L = torch.tensor(train.length)
    y = torch.tensor(train.y)
    w = params["width"]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(HF, w // 2, batch_first=True) if kind == "gru" else None
            self.mlp = nn.Sequential(nn.Linear(Xs.shape[1] + (w // 2 if kind == "gru" else 0), w), nn.ReLU(), nn.Dropout(params["dropout"]), nn.Linear(w, w), nn.ReLU(),
                                     nn.Linear(w, len(RES)))

        def forward(self, xs, h, ln):
            if self.gru is not None:
                out, _ = self.gru(h)
                idx = (ln - 1).clamp(min=0)
                last = out[torch.arange(len(ln)), idx] * (ln > 0).unsqueeze(1).float()      # no history: zero summary
                xs = torch.cat([xs, last], 1)
            return self.mlp(xs)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=params["lr"], weight_decay=params["wd"])
    g = torch.Generator().manual_seed(seed)
    loss_fn = nn.CrossEntropyLoss()
    for _ in range(params["epochs"]):
        net.train()
        perm = torch.randperm(len(y), generator=g)
        for i in range(0, len(y), 1024):
            ix = perm[i:i + 1024]
            loss = loss_fn(net(Xs[ix], H[ix], L[ix]), y[ix])
            opt.zero_grad()
            loss.backward()
            opt.step()
    net.eval()
    return net, (mu, sd)


def predict_net(model, s: Samples) -> np.ndarray:
    import torch

    net, (mu, sd) = model
    with torch.no_grad():
        return torch.softmax(net(torch.tensor((s.state - mu) / sd), torch.tensor(s.hist), torch.tensor(s.length)), 1).numpy().astype(float)


def empirical_probs(M: dv.DriveModel, meta: pl.DataFrame, n_sim: int = 300, seed: int = 0) -> np.ndarray:
    """Monte Carlo drive-result distribution of the drive simulator from each held-out state."""
    import random

    rng = random.Random(seed)
    out = np.zeros((meta.height, len(RES)))
    for i, (d, y, yl) in enumerate(zip(meta["down"].to_list(), meta["ytg"].to_list(), meta["yl"].to_list())):
        c = np.zeros(len(RES))
        for _ in range(n_sim):
            c[RES.index(dv.sim_drive(M, rng, 0.0, 1.0, start=int(yl), down0=int(d), ytg0=int(min(y, yl)))["result"])] += 1
        out[i] = c / n_sim
    return out


def floored(p: np.ndarray, eps: float = 1e-2) -> np.ndarray:
    return (1 - eps) * p + eps / p.shape[1]
