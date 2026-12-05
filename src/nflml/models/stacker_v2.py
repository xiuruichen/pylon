"""Stacker v2: per-position stack of simulator, calibrated consensus, rolling form and simulator spread.

Four designs were declared in docs/overnight/PLAN.md before any result existed; the walk-forward selection rule is in
backtest/stacker_v2_eval.py. Linear designs carry a no-consensus fallback for players without a FantasyPros rank.
"""
import lightgbm as lgb
import numpy as np
import polars as pl

POS = ("QB", "RB", "WR")
ECR_COLS = ("ecr_wf", "ecr_rank")
DESIGNS: dict[str, tuple[list[str], str]] = {
    "A_lin_v1": (["sim", "ecr_wf", "ecr_rank", "l0"], "lin"),
    "B_lin_sd": (["sim", "ecr_wf", "ecr_rank", "l0", "sim_sd"], "lin"),
    "C_gbm": (["sim", "sim_sd", "ecr_wf", "ecr_rank", "l0", "vegas_naive", "pc", "implied_pts", "team_spread"], "gbm"),
    "D_lin_sd_vegas": (["sim", "ecr_wf", "ecr_rank", "l0", "sim_sd", "vegas_naive"], "lin"),
}


def _X(d: pl.DataFrame, cols: list[str]) -> np.ndarray:
    return np.column_stack([np.ones(d.height)] + [d[c].cast(pl.Float64).to_numpy() for c in cols])


def with_pc(d: pl.DataFrame) -> pl.DataFrame:
    return d.with_columns(pl.col("position").replace_strict({"QB": 0, "RB": 1, "WR": 2}, default=-1).alias("pc"))


class StackerV2:
    def __init__(self, design: str = "D_lin_sd_vegas"):
        self.design = design
        self.cols, self.kind = DESIGNS[design]

    def fit(self, df: pl.DataFrame) -> "StackerV2":
        d = with_pc(df.filter(pl.col("played") & pl.col("sim").is_not_null() & pl.col("ppr_actual").is_not_null()))
        if self.kind == "gbm":
            self.m = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=8, min_child_samples=80, subsample=0.8,
                                       subsample_freq=1, reg_lambda=10, verbose=-1, random_state=0)
            self.m.fit(d.select(self.cols).to_numpy().astype(float), d["ppr_actual"].to_numpy())
            return self
        self.full, self.noecr = {}, {}
        no_ecr = [c for c in self.cols if c not in ECR_COLS]
        for p in POS:
            g = d.filter(pl.col("position") == p)
            a = g.drop_nulls(self.cols)
            self.full[p] = np.linalg.lstsq(_X(a, self.cols), a["ppr_actual"].to_numpy(), rcond=None)[0]
            b = g.drop_nulls(no_ecr)
            self.noecr[p] = np.linalg.lstsq(_X(b, no_ecr), b["ppr_actual"].to_numpy(), rcond=None)[0]
        return self

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        d = with_pc(df)
        if self.kind == "gbm":
            out = self.m.predict(d.select(self.cols).to_numpy().astype(float))
        else:
            out = np.full(d.height, np.nan)
            pos = d["position"].to_numpy()
            has_ecr = (d["ecr_wf"].is_not_null() & d["ecr_rank"].is_not_null()).to_numpy()
            no_ecr = [c for c in self.cols if c not in ECR_COLS]
            for p in POS:
                for mask, w, cols in ((has_ecr, self.full[p], self.cols), (~has_ecr, self.noecr[p], no_ecr)):
                    i = (pos == p) & mask
                    if i.any():
                        out[i] = _X(d.filter(pl.Series(i)), cols) @ w
        sim = d["sim"].cast(pl.Float64).to_numpy()
        out = np.where(np.isnan(out), sim, out)                 # last resort: the simulator itself
        return np.clip(out, 0.0, None)


QS = (0.025, 0.05, 0.10, 0.25, 0.75, 0.90, 0.95, 0.975)


def residual_quantiles(res: pl.DataFrame, qs=QS) -> dict:
    """Conformal-style bands: residual (actual - pred) quantiles by position and sim_sd tercile (terciles from `res`)."""
    out = {}
    for p in POS:
        g = res.filter(pl.col("position") == p)
        cuts = (float(g["sim_sd"].quantile(0.333)), float(g["sim_sd"].quantile(0.667)))
        for b, (lo, hi) in enumerate([(-1e9, cuts[0]), (cuts[0], cuts[1]), (cuts[1], 1e9)]):
            h = g.filter((pl.col("sim_sd") > lo) & (pl.col("sim_sd") <= hi))
            out[(p, b)] = {"cuts": cuts, "q": {q: float(h["resid"].quantile(q)) for q in qs}, "n": h.height}
    return out


def apply_bands(df: pl.DataFrame, pred: np.ndarray, rq: dict) -> pl.DataFrame:
    """Add lo/hi columns for 50/80/95 intervals from residual quantiles; lower bounds clipped at 0."""
    pos = df["position"].to_numpy()
    sd = df["sim_sd"].to_numpy()
    names = {"lo95": 0.025, "lo90": 0.05, "lo80": 0.10, "lo50": 0.25, "hi50": 0.75, "hi80": 0.90, "hi90": 0.95, "hi95": 0.975}
    cols = {k: np.full(df.height, np.nan) for k in names}
    for p in POS:
        cuts = rq[(p, 0)]["cuts"]
        b = np.where(sd <= cuts[0], 0, np.where(sd <= cuts[1], 1, 2))
        for bi in range(3):
            i = (pos == p) & (b == bi)
            if not i.any():
                continue
            q = rq[(p, bi)]["q"]
            for name, key in names.items():
                cols[name][i] = pred[i] + q[key]
    for k in ("lo95", "lo90", "lo80", "lo50"):
        cols[k] = np.clip(cols[k], 0.0, None)
    return df.with_columns([pl.Series(k, v) for k, v in cols.items()]).with_columns(pl.Series("stack_pred", pred))
