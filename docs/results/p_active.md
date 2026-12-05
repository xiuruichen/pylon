# P(active): will a rostered player actually play? (T3)

Command: `uv run nflml walkforward` (once), then `uv run nflml active-eval`. Exploratory (2022-2026 seen before); walk-forward, test season
s predicted only from seasons < s. n = 34,009 rostered QB/RB/WR player-games; 63.5% played (offense snaps > 0 or a stat line).

The simulator's old `p_active` was each player's appearance rate over the team's previous 6 games. It is miscalibrated: it averages
0.64 against a 0.635 play rate overall, but deciles run 0.17 predicted vs 0.31 observed at the bottom and 1.00 vs 0.91 at the top.

| model | Brier | log-loss | AUC |
|---|---|---|---|
| appearance rate (old) | 0.189 | 0.713 | 0.776 |
| appearance rate, Platt-recalibrated | 0.183 | 0.541 | 0.774 |
| **LightGBM on pre-gameday features** | **0.116** | **0.364** | **0.912** |

Features: appearance rate, final injury-report status and practice participation (a report stamped on or after gameday is treated as
unknown; a leakage test enforces this and no report in the data was that late), usage priors, recent form, position, spread/total
context, and whether FantasyPros ranks the player. Ablation (same walk-forward): without injury report AUC 0.875; without consensus
rank 0.874; without both 0.826. No single group explains the gain.

**Unconditional expected points** (P(play) x simulated points if he plays, scored against actual points with 0 when inactive; what start/sit
decisions actually face): MAE 3.58 vs 4.00 for the appearance-rate version (difference -0.418, 95% CI [-0.463, -0.375]); within-position-week
Spearman 0.717 vs 0.624; the oracle that knows who plays reaches 0.844. Calibration by decile is close to the diagonal (e.g. 0.68 predicted,
0.67 observed). Probabilities are not used inside the simulator's roster sampling yet (T5 uses them in the stacker).

Limits: the final injury report is the last pre-gameday update, not the Sunday inactive list; "played" includes any snap; seasons 2020-2021
only provide training data for the earliest test year.
