"""Collect the numbers behind the paper's figures into docs/paper/inputs.json (from the run folders, when present) and draw the figures from that file.

Usage: uv run python scripts/make_paper_figs.py [--collect]
"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs" / "paper"
RUNS = Path(os.environ.get("NFLML_DATA_DIR") or Path(os.environ.get("LOCALAPPDATA", "")) / "nflml") / "runs"
INK, MUT, ACC, ACC2 = "#222222", "#888888", "#2a6f97", "#c8553d"


def collect() -> dict:
    g_dev = json.loads((RUNS / "game_sim_eval_2018_2023.json").read_text())
    g_val = json.loads((RUNS / "game_sim_eval_2024_2024.json").read_text())
    games = {}
    for tag, d in (("dev_2018_2023", g_dev), ("validation_2024", g_val)):
        games[tag] = {n: {"logloss": m["metrics"]["logloss"], "vs_vegas": m.get("vs_vegas", {}).get("logloss")} for n, m in d["models"].items()}
    play = {t: json.loads((RUNS / "play_nn" / f"eval_{t}.json").read_text()) for t in ("dev", "validation")}
    play = {t: {"mean": p["mean_full_log_score"], "vs_empirical": {k: v for k, v in p["paired"].items() if k.endswith("_minus_empirical")}} for t, p in play.items()}
    out = {"games": games, "play": play, "event_study": json.loads((ROOT / "docs/results/qb_injury_did.json").read_text()),
           "decisions": json.loads((ROOT / "docs/results/decisions_mdp.json").read_text())}
    (PAPER / "inputs.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def fig_games(d):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True)
    order = ["vegas", "ridge_market", "gbm_market", "gbm_free", "ridge_free", "elo", "bayes_pts", "game_sim"]
    for ax, (tag, title) in zip(axs, (("dev_2018_2023", "Development 2018 to 2023"), ("validation_2024", "Validation 2024"))):
        g = d["games"][tag]
        ys = list(range(len(order)))[::-1]
        for y, n in zip(ys, order):
            v = g[n]["vs_vegas"]
            if v:
                ax.plot(v[1:], [y, y], color=MUT, lw=1.2)
                ax.plot([v[0]], [y], "o", color=ACC2 if n == "game_sim" else ACC, ms=4)
            else:
                ax.plot([0], [y], "o", color=INK, ms=4)
        ax.axvline(0, color=MUT, lw=0.6, ls=":")
        ax.set_yticks(ys)
        ax.set_yticklabels(order, fontsize=8)
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("log loss minus Vegas (lower is better)", fontsize=8)
        style(ax)
    fig.tight_layout()
    fig.savefig(PAPER / "figs" / "fig1_games.png", dpi=200)


def fig_play(d):
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    names = [("lgbm_ctx", "LightGBM, context"), ("lgbm_full", "LightGBM, team features"), ("nn_ctx", "Neural net, context"), ("nn_full", "Neural net, team features")]
    for i, (k, lab) in enumerate(names[::-1]):
        for j, (tag, col) in enumerate((("dev", MUT), ("validation", ACC))):
            v = d["play"][tag]["vs_empirical"][f"{k}_minus_empirical"]
            y = i + (0.12 if j else -0.12)
            ax.plot(v["ci95"], [y, y], color=col, lw=1.2)
            ax.plot([v["mean_diff"]], [y], "o", color=col, ms=4, label=tag if i == 0 else None)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([n[1] for n in names[::-1]], fontsize=8)
    ax.set_xlabel("full-play log score minus empirical tables", fontsize=8)
    ax.axvline(0, color=MUT, lw=0.6, ls=":")
    ax.legend(frameon=False, fontsize=7)
    style(ax)
    fig.tight_layout()
    fig.savefig(PAPER / "figs" / "fig2_play_models.png", dpi=200)


def fig_event(d):
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for key, col, lab in (("primary_base_g_minus_1", MUT, "pre-specified base (game g-1)"), ("post_hoc_base_pre_mean", ACC2, "post hoc base (mean of games g-4 to g-2)")):
        es = d["event_study"][key]["cohort_ppr"]["event_study"]
        pts = [(r["e"], r["att"], r["ci95"]) for r in es if r["att"] is not None]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=col, ms=3.5, lw=1, label=lab)
        ax.fill_between([p[0] for p in pts], [p[2][0] for p in pts], [p[2][1] for p in pts], color=col, alpha=0.12, lw=0)
    ax.axhline(0, color=MUT, lw=0.6, ls=":")
    ax.axvline(-0.5, color=MUT, lw=0.6, ls="--")
    ax.set_xlabel("games relative to the starter's first missed game", fontsize=8)
    ax.set_ylabel("cohort PPR points per game, ATT", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    style(ax)
    fig.tight_layout()
    fig.savefig(PAPER / "figs" / "fig3_qb_event_study.png", dpi=200)


def fig_fourth(d):
    g = d["decisions"]["comparison"]["go_by_ytg"]
    ks = sorted(int(k) for k in g)
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.plot(ks, [g[str(k)]["coach"] * 100 for k in ks], "o-", color=MUT, ms=4, lw=1, label="coaches")
    ax.plot(ks, [g[str(k)]["model"] * 100 for k in ks], "o-", color=ACC, ms=4, lw=1, label="model (expected points)")
    ax.set_xlabel("yards to go on fourth down", fontsize=8)
    ax.set_ylabel("go-for-it rate, percent", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    style(ax)
    fig.tight_layout()
    fig.savefig(PAPER / "figs" / "fig4_fourth_down.png", dpi=200)


if __name__ == "__main__":
    PAPER.mkdir(parents=True, exist_ok=True)
    (PAPER / "figs").mkdir(exist_ok=True)
    data = collect() if "--collect" in sys.argv or not (PAPER / "inputs.json").exists() else json.loads((PAPER / "inputs.json").read_text(encoding="utf-8"))
    fig_games(data)
    fig_play(data)
    fig_event(data)
    fig_fourth(data)
    print("figures written to", PAPER / "figs")
