"""Report figures from the saved result files (no recomputation). Writes PNGs to docs/img/."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from nflml.config import ROOT, settings  # noqa: E402

OUT = ROOT / "docs" / "img"
INK, MUTED, PURPLE, TEAL, PINK, YELLOW, BLUE = "#1d1d24", "#8b8b98", "#6f5cff", "#12b8a0", "#e0559e", "#e0a82e", "#2f8fe0"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold", "axes.titlesize": 11})


def _latest(pattern: str) -> dict:
    files = sorted((settings.data_dir / "runs").glob(pattern))
    return json.loads(files[-1].read_text(encoding="utf-8"))


def ablation() -> None:
    t = _latest("ablation_2*.json")["table"]
    keys = [k for k in t if k.startswith("full sim") or k.startswith("+")]
    mae = [t[k]["mae"] for k in keys]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    ax.barh(range(len(keys))[::-1], mae, color=[PURPLE, BLUE, BLUE, TEAL, YELLOW][: len(keys)])
    for i, v in zip(range(len(keys))[::-1], mae):
        ax.text(v + 0.05, i, f"{v:.2f}", va="center", fontsize=9)
    ax.set_yticks(range(len(keys))[::-1], [k.replace("+ true ", "+ true ").replace(" (no oracle)", "") for k in keys], fontsize=9)
    ax.set_xlabel("MAE (fantasy points) on 2021 validation")
    ax.set_title("Where the error lives: replace simulated stages with realized values")
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png", dpi=160)
    plt.close(fig)


def error_ladder() -> None:
    lb = _latest("stacker_v2_eval_2*.json")["leaderboard_2024_2026"]
    order = [("l0", "rolling average"), ("vegas_naive", "Vegas-naive"), ("ecr_wf", "calibrated consensus"), ("sim", "simulator"),
             ("stack_5050", "50/50 blend"), ("stack_v2", "stacker")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.3))
    for ax, key, title in ((a, "mae", "MAE (lower is better)"), (b, "spearman", "Rank correlation (higher is better)")):
        vals = [lb[k][key] for k, _ in order]
        ax.bar(range(len(order)), vals, color=[MUTED, MUTED, PINK, PURPLE, BLUE, TEAL])
        ax.set_xticks(range(len(order)), [n for _, n in order], rotation=28, ha="right", fontsize=8)
        lo = min(vals) - (0.05 if key == "mae" else 0.03)
        ax.set_ylim(lo, max(vals) + (0.05 if key == "mae" else 0.02))
        for i, v in enumerate(vals):
            ax.text(i, v + (0.004 if key == "mae" else 0.002), f"{v:.3f}", ha="center", fontsize=8)
        ax.text(0.01, 0.98, "y-axis truncated", transform=ax.transAxes, fontsize=7, color=MUTED, va="top")
        ax.set_title(title)
    fig.suptitle("Walk-forward accuracy on played QB/RB/WR with a consensus rank, 2024-2026", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "error_ladder.png", dpi=160)
    plt.close(fig)


def band_calibration() -> None:
    bands = _latest("stacker_v2_eval_2*.json")["bands_2024_2026"]
    conf, raw = bands["conformal_stack"], bands["raw_simulator"]
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0.4, 1], [0.4, 1], color=MUTED, lw=1, ls="--", label="perfect calibration")
    ax.plot([0.5, 0.8, 0.9, 0.95], [conf["cov50"], conf["cov80"], conf["cov90"], conf["cov95"]], "o-", color=TEAL, label="stack + conformal bands")
    ax.plot([0.5, 0.9], [raw["cov50"], raw["cov90"]], "s-", color=PINK, label="raw simulator quantiles")
    ax.set_xlabel("nominal coverage")
    ax.set_ylabel("observed coverage")
    ax.set_title("Prediction intervals, 2024-2026")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "band_calibration.png", dpi=160)
    plt.close(fig)


def p_active_calibration() -> None:
    d = _latest("active_eval_2*.json")
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls="--")
    for key, color, label, mk in (("calibration_appearance_rate", PINK, "appearance rate (old)", "s"), ("calibration_model", TEAL, "learned P(active)", "o")):
        ax.plot([r["pred"] for r in d[key]], [r["obs"] for r in d[key]], mk + "-", color=color, label=label)
    p = d["probabilities"]
    ax.set_title(f"P(active): AUC {p['model']['auc']:.2f} vs {p['appearance_rate']['auc']:.2f}")
    ax.set_xlabel("predicted probability of playing")
    ax.set_ylabel("observed frequency")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "p_active_calibration.png", dpi=160)
    plt.close(fig)


def prospects() -> None:
    d = _latest("prospects_2*.json")
    names = ["M0_mean", "M1_capital", "M2_capital_body", "M3_capital_athletic", "M4_full"]
    labels = ["position\nmean", "draft\ncapital", "capital +\nage/body", "capital +\nathletic", "everything"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=False)
    for ax, key, title in ((axes[0], "all", "all prospects (n=1,180)"), (axes[1], "late_picks_gt100", "picks after #100 (n=717)"), (axes[2], "round1", "round 1 (n=159)")):
        vals = [d[key]["rmse"][m] for m in names]
        ax.bar(range(5), vals, color=[MUTED, TEAL, BLUE, YELLOW, PINK])
        ax.set_xticks(range(5), labels, fontsize=7)
        ax.set_ylim(min(vals) * 0.9, max(vals) * 1.03)
        for i, v in enumerate(vals):
            ax.text(i, v + max(vals) * 0.006, f"{v:.1f}", ha="center", fontsize=8)
        ax.text(0.01, 0.98, "y-axis truncated", transform=ax.transAxes, fontsize=7, color=MUTED, va="top")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("rookie-year PPR RMSE (points)")
    fig.suptitle("Does athleticism add anything beyond draft capital? Walk-forward by draft class, 2008-2025", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "prospects.png", dpi=160)
    plt.close(fig)


def role_correlations() -> None:
    d = _latest("joint_2*.json")["role_pair_residual_corr"]
    pairs = list(d)
    sim = [d[p]["simulated"] for p in pairs]
    real = [d[p]["realized"] for p in pairs]
    err = [[d[p]["realized"] - d[p]["realized_ci95"][0] for p in pairs], [d[p]["realized_ci95"][1] - d[p]["realized"] for p in pairs]]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = range(len(pairs))
    ax.bar([i - 0.2 for i in x], sim, 0.4, color=PURPLE, label="simulated (emergent, nothing fitted)")
    ax.bar([i + 0.2 for i in x], real, 0.4, yerr=err, color=MUTED, capsize=3, label="realized (95% CI)")
    ax.set_xticks(list(x), pairs, fontsize=9)
    ax.axhline(0, color=INK, lw=0.6)
    ax.set_ylabel("residual correlation")
    ax.set_title("Teammate co-movement, 2021 validation")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "role_correlations.png", dpi=160)
    plt.close(fig)


def make_figures() -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (ablation, error_ladder, band_calibration, p_active_calibration, prospects, role_correlations):
        f()
    return sorted(p.name for p in OUT.glob("*.png"))
