# Stacker v2, calibrated intervals and the P(active)-weighted forecast (T1, T4, T5)

Reproduce: `uv run nflml walkforward --force` (annual-refit table), `uv run nflml active-eval`, `uv run nflml stacker-v2-eval`. Numbers are from clean, deterministic runs: the table and P(active)
at commit `98d497a`, the stacker evaluation at `b0d96ba`. All results are exploratory (seasons 2020-2026 were seen) but strictly walk-forward: season s is predicted by models trained on seasons < s
only, and the simulator itself is refit every year (`train_end = s - 1`).

## The rebuilt foundation
The first stacker was trained on predictions from a simulator frozen at 2021 while the live forecast used a fresher one. The walk-forward table removes that mismatch: 48,367 rostered QB/RB/WR
player-games (2020-2026), including players who did not play, with the simulator's mean, standard deviation and quantiles, play flag, consensus, Vegas-naive and rolling-form features. The QB fixes
(`qb_bias.md`) cut the simulator's held-out QB bias from -1.02 to -0.67 points; simulator MAE on played rows moved from 4.624 to 4.607.
Simulation draws are now bit-reproducible (an earlier unordered array made reruns differ by Monte Carlo noise; see `configs/preregistration_2026_w13_w18.addendum.md`).

## Designs were declared before results, and they are tied
In `docs/overnight/PLAN.md`: A) linear [sim, calibrated consensus, consensus rank, rolling form]; B) A + simulator sd; C) LightGBM on nine features; D) B + Vegas-naive. Rule: lowest mean MAE on
held-out 2024-2025, 2026 confirms. Mean 2024-2025 MAE: **A 4.4428**, B 4.4453, **C 4.4424**, D 4.4442. The four designs are indistinguishable (0.003 apart), and the rule's pick flips with Monte Carlo
noise: the first build picked A, this deterministic build picks C by 0.0004. The production design is the pre-registered **A**, the simplest. Honest reading: extra features and a gradient-boosted model
do not help; the information is in the simulator, the consensus and recent form.

## Point accuracy (production design A; played players with a consensus rank, 2024-2026, n = 9,662)
| forecast | MAE | RMSE | Spearman |
|---|---|---|---|
| rolling EWMA | 4.684 | 6.421 | 0.592 |
| Vegas-naive | 4.745 | 6.374 | 0.599 |
| calibrated consensus (walk-forward curve) | 4.734 | 6.306 | 0.638 |
| simulator | 4.636 | 6.363 | 0.609 |
| 50/50 simulator + consensus | 4.609 | 6.213 | 0.634 |
| **stacker (design A)** | **4.472** | **6.149** | **0.641** |

MAE differences (95% CI, week-clustered bootstrap): stacker vs calibrated consensus **-0.262 [-0.288, -0.233]**; vs 50/50 blend -0.137 [-0.159, -0.114]; vs simulator -0.164 [-0.209, -0.119].
2026 alone: stacker 4.477 vs consensus 4.733 vs simulator 4.643. The stacker ranks players at least as well as consensus.

## Calibrated intervals (residual quantiles from earlier held-out seasons only; 2024-2026, n = 12,374)
| band | 50% coverage | 80% | 90% | 95% | mean width (50% / 90%) | interval score (90%) |
|---|---|---|---|---|---|---|
| raw simulator quantiles | 39.8% | n/a | 69.4% | n/a | 7.0 / 17.3 | 24.2 |
| **stack + conformal residual bands** | **50.5%** | **80.1%** | **89.2%** | **94.2%** | 6.4 / 17.4 | **23.6** |

The raw simulator band is badly overconfident (its nominal 90% interval covers 69%); the conformal bands hit nominal at every level. 90% coverage by position: RB 89.7%, WR 90.0%, QB 84.5% (QB bands are a little tight).

## Unconditional expected points (0 when inactive; 2022-2026, n = 34,009 rostered players)
| forecast | MAE | RMSE | Spearman |
|---|---|---|---|
| stacker x appearance rate | 3.822 | 5.819 | 0.658 |
| **stacker x learned P(active)** | **3.448** | **5.372** | **0.734** |
| oracle (knows who plays) | 2.838 | 4.894 | 0.855 |

Difference -0.374 [-0.415, -0.332]. The learned play probability (`p_active.md`) recovers about 38% of the gap between the appearance-rate forecast and the oracle.

## Decisions for this stacker (2024-2026; 504 team-weeks of 12-team leagues, lineups vs calibrated-consensus lineups)
Start/sit accuracy (same-position pairs): stacker **0.7699** vs calibrated consensus **0.7688** (+0.0011, CI [-0.0002, 0.0024]); simulator alone 0.7569 (-0.0119 [-0.0159, -0.0081]); 50/50 blend 0.7676 (-0.0012 [-0.0037, 0.0011]).
Lineup points: stacker 81.61 vs consensus 81.37 (+0.24, CI [-0.10, 0.59]); win rate 0.504 vs 0.500 (+0.004, CI [-0.004, 0.014]). **No demonstrable lineup edge**; head-to-head outcomes are dominated by luck at this sample size.

## Limits
Linear stack weights are fit on a few seasons; QB intervals are slightly narrow; the 2026 season is partial; all of this is post-hoc relative to the locked test, so the confirmatory check is the pre-registered 2026 weeks 13-18
holdout (`configs/preregistration_2026_w13_w18.json` and its addendum).

## Chunk 3: interval band designs (2026-12-06, exploratory)

Protocol in `docs/PLAN_V2.md`, written before scoring; code `backtest/bands_eval.py` on the saved walk-forward residual table (test seasons 2024-2026, n = 12,374). A = current (all earlier seasons, by position and simulator-sd tercile); B = only the two most recent earlier seasons; C = adaptive conformal inference on residuals scaled by simulator sd.

| design | mean gap to nominal (QB/RB/WR x 50/80/90/95) | QB 90% coverage | RB 90% | WR 90% | 90% interval score (all) | 90% width (all) |
|---|---|---|---|---|---|---|
| A all earlier | 0.0182 | 84.5% | 89.7% | 90.0% | 23.62 | 17.36 |
| B last two seasons | 0.0147 | 85.3% | 89.0% | 90.2% | 23.62 | 17.40 |
| C ACI, scaled | 0.0122 | 86.5% | 89.1% | 89.7% | 24.05 | 15.98 |

By the declared rule B and C are tied (gap within 0.005), and the lower interval score picks B, which improves the gap over A by 0.0035. That is a small gain. **The QB shortfall is not fixed by any design** (84.5% to 86.5% at a nominal 90%), so it is not an error-scale drift that recency or adaptation removes; QB scores are more heavy-tailed than the residual bands allow. A lead, not a finding: C gives RB and WR intervals about 12% narrower at the same coverage (90% width 14.6 against 16.5), but its QB intervals are wider and its overall interval score is worse. No band design is changed in the frozen forecast.
