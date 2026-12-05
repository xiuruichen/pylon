# Stacker v2, calibrated intervals and the P(active)-weighted forecast (T1, T4, T5)

Reproduce: `uv run nflml walkforward` (annual-refit table, built at clean commit `57df1e5`), `uv run nflml active-eval`, `uv run nflml stacker-v2-eval`.
All results here are exploratory (seasons 2020-2026 were seen) but strictly walk-forward: season s is predicted by models trained on seasons < s only,
and the simulator itself is refit every year (`train_end = s - 1`).

## The rebuilt foundation
The earlier stacker was trained on predictions from a simulator frozen at 2021 while the live forecast used a fresher one. The walk-forward table
removes that mismatch: 48,367 rostered QB/RB/WR player-games (2020-2026), including players who did not play, with the simulator's mean, standard
deviation and quantiles, play flag (offense snaps > 0 or a stat line), consensus, Vegas-naive and rolling-form features.
The QB fixes (see `qb_bias.md`) cut the simulator's held-out QB bias from -1.02 to -0.68 points; simulator MAE on played rows moved from 4.624 to 4.609.

## Designs were declared before results
In `docs/overnight/PLAN.md`: A) linear [sim, calibrated consensus, consensus rank, rolling form] (stacker v1); B) A + simulator sd; C) LightGBM on
nine features; D) B + Vegas-naive. Rule: lowest mean MAE on held-out 2024-2025; 2026 confirms. Mean 2024-2025 MAE: **A 4.4421**, B 4.4448, C 4.4443, D 4.4446.
The four designs are indistinguishable, so the rule keeps the simplest (A). Honest reading: extra features and a gradient-boosted model do not help;
the information is in the simulator, the consensus and recent form.

## Point accuracy (played players with a consensus rank, 2024-2026, n = 9,662)
| forecast | MAE | RMSE | Spearman |
|---|---|---|---|
| rolling EWMA | 4.684 | 6.421 | 0.592 |
| Vegas-naive | 4.745 | 6.374 | 0.599 |
| calibrated consensus (walk-forward curve) | 4.734 | 6.306 | 0.638 |
| simulator | 4.637 | 6.364 | 0.610 |
| 50/50 simulator + consensus | 4.610 | 6.214 | 0.634 |
| **stacker (design A)** | **4.473** | **6.149** | **0.640** |

MAE differences (95% CI, week-clustered bootstrap): stacker vs calibrated consensus **-0.262 [-0.288, -0.234]**; vs 50/50 blend -0.138 [-0.160, -0.116];
vs simulator -0.165 [-0.211, -0.120]. 2026 alone: stacker 4.477 vs consensus 4.733 vs simulator 4.640. The stacker ranks players at least as well as consensus.

## Calibrated intervals (conformal-style, residuals from earlier held-out seasons only; 2024-2026, n = 12,374)
| band | 50% coverage | 80% | 90% | 95% | mean width (50% / 90%) | interval score (90%) |
|---|---|---|---|---|---|---|
| raw simulator quantiles | 39.8% | n/a | 69.4% | n/a | 7.0 / 17.3 | 24.1 |
| **stack + conformal residual bands** | **50.3%** | **80.0%** | **89.1%** | **94.2%** | 6.3 / 17.3 | **23.7** |

The raw simulator band is badly overconfident (its nominal 90% interval covers 69%); the conformal bands hit nominal at every level with narrower 50% and
equal 90% width. 90% coverage by position: RB 89.8%, WR 89.7%, QB 84.7% (QB bands are a little tight).

## Unconditional expected points (0 when inactive; what start/sit decisions face; 2022-2026, n = 34,009 rostered players)
| forecast | MAE | RMSE | Spearman |
|---|---|---|---|
| stacker v1 x appearance rate | 3.821 | 5.818 | 0.658 |
| **stacker x learned P(active)** | **3.448** | **5.371** | **0.734** |
| oracle (knows who plays) | 2.838 | 4.894 | 0.855 |

Difference -0.374 [-0.418, -0.332]. The learned play probability (see `p_active.md`) recovers about 38% of the gap between the old appearance-rate
forecast and the oracle.

## Limits
Linear stack weights are fit on a few seasons; QB intervals are slightly narrow; the 2026 season is partial; all of this is post-hoc relative to the
locked test, so the confirmatory check is the pre-registered 2026 weeks 14-18 holdout (see `configs/preregistration_2026_w14_18.json`).
