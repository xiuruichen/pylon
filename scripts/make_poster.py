"""One-page project poster (PDF) from the paper's figures and numbers. Usage: uv run python scripts/make_poster.py"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "docs" / "paper" / "figs"
OUT = ROOT / "docs" / "poster" / "pylon_poster.pdf"
INK, MUT = "#222222", "#777777"

fig = plt.figure(figsize=(11.7, 16.5))   # A3 portrait
fig.text(0.05, 0.965, "Pylon: calibrated, pre-registered NFL forecasting", fontsize=26, weight="bold", color=INK)
fig.text(0.05, 0.945, "Open source, free data; walk-forward evaluation, a locked test season, hash-archived live forecasts, and the negative results.\ngithub.com/xiuruichen/pylon", fontsize=10.5, color=MUT, va="top")
facts = [
    ("Against the market", "Football-only game models trail the Vegas closing line by about 0.02 log loss. Adding the line gets close, never ahead; a search-adjusted test finds no model that beats it (p = 1.00)."),
    ("Fantasy points", "On the pre-registered 2022-2025 test, simulator error 4.776 against 4.983 for consensus (difference -0.207, CI -0.265 to -0.149); about half of the margin is a stale consensus curve; consensus still ranks players better and no lineup edge was found."),
    ("What failed", "A market-free game simulator failed validation (0.6388 against 0.6072 log loss) and was not frozen; the pre-specified quarterback-absence study failed its pre-trend check."),
    ("Live record", "Weeks 13 to 18 of 2026 are pre-registered; each forecast is archived with a SHA-256 before kickoff and scored only on games played afterwards."),
]
for i, (h, t) in enumerate(facts):
    x = 0.05 + (i % 2) * 0.47
    y = 0.905 - (i // 2) * 0.075
    fig.text(x, y, h, fontsize=13, weight="bold", color=INK)
    fig.text(x, y - 0.012, "\n".join(__import__("textwrap").wrap(t, 62)), fontsize=9.5, color=INK, va="top")
panels = [("fig1_games.png", [0.04, 0.50, 0.92, 0.22]), ("fig2_play_models.png", [0.04, 0.27, 0.45, 0.21]), ("fig4_fourth_down.png", [0.51, 0.27, 0.45, 0.21]), ("fig3_qb_event_study.png", [0.04, 0.04, 0.55, 0.21])]
for name, rect in panels:
    ax = fig.add_axes(rect)
    ax.imshow(mpimg.imread(FIG / name))
    ax.axis("off")
fig.text(0.62, 0.20, "Method notes", fontsize=13, weight="bold", color=INK)
fig.text(0.62, 0.185, "\n".join(__import__("textwrap").wrap("Dynamic Bayesian ratings with a Kalman filter (never a smoother); play-outcome models compared on one factorization (empirical tables, LightGBM, neural ensemble); a fourth-down decision model solved by dynamic programming; a staggered difference-in-differences. All comparisons carry bootstrap intervals; development, validation and locked seasons are kept apart. Details and limits: docs/paper/paper.md.", 52)), fontsize=9, color=INK, va="top")
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
print("wrote", OUT)
