# P(active): will a rostered player actually play? (T3)

Reproduce: `uv run nflml walkforward` (once), then `uv run nflml active-eval`. Numbers below are from the clean, deterministic run at commit `98d497a` (earlier runs at dirty trees differed in the third decimal).
Exploratory (2022-2026 seen before); walk-forward, test season s predicted only from seasons < s. n = 34,009 rostered QB/RB/WR player-games; 63.5% played (offense snaps > 0 or a stat line).

The simulator's old `p_active` was each player's appearance rate over the team's previous 6 games. It is miscalibrated: it averages 0.64 against a 0.635 play rate overall, but its deciles run
0.17 predicted vs 0.31 observed at the bottom and 1.00 vs 0.91 at the top.

| model | Brier | log-loss | AUC |
|---|---|---|---|
| appearance rate (old) | 0.189 | 0.713 | 0.776 |
| appearance rate, Platt-recalibrated | 0.183 | 0.541 | 0.774 |
| **LightGBM on pre-gameday features** | **0.116** | **0.364** | **0.912** |

Features: appearance rate, final injury-report status and practice participation, usage priors, recent form, position, spread/total context, and whether FantasyPros ranks the player.
Leakage guard: an injury report stamped on or after gameday is treated as unknown (`tests/leakage/test_active_reports.py`); in the data 17 rows (0.05%) were that late and were dropped.
Ablation (same walk-forward): without the injury report AUC 0.875; without consensus rank 0.874; without both 0.826. No single group explains the gain.

**Unconditional expected points** (P(play) x simulated points if he plays, scored against actual points with 0 when inactive; what start/sit decisions face): MAE 3.548 vs 3.960 for the
appearance-rate version (difference -0.412, 95% CI [-0.457, -0.367]); within-position-week Spearman 0.716 vs 0.627; an oracle that knows who plays reaches 2.926 / 0.846. Calibration by decile is close
to the diagonal (e.g. 0.68 predicted, 0.67 observed). In the stacker's evaluation (design A x this probability, `stacker_v2.md`) the same comparison gives 3.448 vs 3.822.

Limits: the final injury report is the last pre-gameday update, not the Sunday inactive list; "played" includes any snap; seasons 2020-2021 only provide training data for the earliest test year.
