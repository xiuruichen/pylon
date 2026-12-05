# nflml technical report

*A layered game simulator, a learned stack, a play-probability model and calibrated intervals for weekly NFL fantasy forecasts, evaluated with locked seasons, pre-registration and provenance.*

## Abstract
We forecast PPR fantasy points for NFL quarterbacks, running backs and receivers. A three-stage simulator produces full outcome distributions whose teammate correlations
emerge from a shared simulated game script. A per-position stack that adds free FantasyPros consensus (recalibrated walk-forward) and recent form beats calibrated consensus
on point error by 0.26 points MAE (95% CI 0.23 to 0.29) over 2024-2026 while matching its ranking quality; conformal bands reach nominal coverage, and a learned
play-probability model (AUC 0.91) cuts unconditional error by a further 0.37. A pre-specified test shows that combine athleticism adds no predictive value for rookie
production beyond draft slot. No forecaster demonstrably wins fantasy lineups. The evaluation infrastructure is part of the contribution: perturbation leakage tests,
run-once locked seasons, a pre-registered forward holdout, an immutable forecast archive and run provenance, plus a documented trail of defects caught by independent review.

## 1. Problem and data
Target: weekly PPR points for QB/RB/WR in redraft leagues. Data are free: nflverse play-level and weekly tables (stats, snaps, injuries, rosters, schedules with Vegas lines,
combine, draft), and the FantasyPros expert-consensus-ranking (ECR) archive, whose rows carry their own scrape date (we verified against an upstream snapshot that no old row
was rewritten). Every feature is point-in-time: strictly earlier games, injury reports stamped before gameday, ECR scraped at most four days before gameday.

## 2. Method
**Stage 1, game script.** Home and away points are drawn from a Gaussian copula over negative-binomial marginals whose mean is a fitted multiple of Vegas implied points;
plays and dropback rate are then conditioned on the *simulated* margin and total (trailing teams throw more), and touchdowns come from an empirical points-to-TD table.
Checks: simulated mean margin matches the spread within 0.004 points; simulated margin-vs-pass-share correlation is -0.57 against -0.53 realized.

**Stage 2, usage.** Targets and carries are allocated by Dirichlet-multinomial draws around exponentially weighted shares, with an "other" bucket for unlisted players (TE/FB);
the concentration is solved from training data by moments. Rosters are pre-game: players who appeared in a team's previous six games, each active with his empirical appearance rate.

**Stage 3, efficiency.** Catches are binomial, yards are gamma sums around shrunken player rates, one shared team efficiency shock couples the offense, touchdowns are allocated by
touches times position-specific TD propensity, and QB passing yards and TDs are *derived* from receivers (an accounting identity), split among active QBs with an empirical
primary-QB share. Expected 2-point conversions are added.

**Stacker.** Per position, linear in simulator mean, calibrated consensus points, consensus rank and rolling form, with a fallback for players without a consensus rank. Four designs
(linear, + simulator sd, LightGBM, + Vegas) were declared before results; the pre-specified rule (lowest mean 2024-2025 MAE) kept the simplest, as the four tied within 0.003 MAE.

**Play probability.** LightGBM on appearance rate, the last pre-gameday injury and practice status, usage priors, form, position, game context and whether consensus ranks the player.

**Intervals.** Residual quantiles from earlier held-out seasons by position and simulator-spread tercile (conformal-style).

**Prospects.** Per-position ridge of rookie-year PPR on draft capital, age/body, and athletic testing; walk-forward by draft class.

## 3. Evaluation protocol and integrity controls
- Walk-forward everywhere: season s uses only earlier seasons, and the simulator is refit annually (`walkforward.py`).
- **Locked test.** 2022-2025 was evaluated exactly once from a frozen, pre-registered config (`configs/preregistration.json`); the runner refuses a second run and the simulator refuses test seasons without an explicit flag.
- **Pre-registered live holdout.** Weeks 13-18 of 2026 (`configs/preregistration_2026_w13_w18.json`), frozen code tag `prereg-2026`, archived forecasts with SHA-256, a scoring rule that credits only games that kicked off after the archive date.
- **Leakage tests.** Scramble all data at or after a cutoff and assert every earlier feature and prediction is unchanged (stats, rosters, prospects, injury reports); a pseudo-live test hides a whole week, forecasts it through the live path and asserts exact equality of every stacker and play-probability input against the training table.
- **Provenance.** Every result file records the git SHA, a dirty flag and SHA-256 of each raw table; overnight reruns at clean commits reproduce the numbers.
- **Audit trail.** Independent review found and we fixed: a roster built from who played (which had produced a spurious edge over consensus), a join that double-counted traded players, an over-stated leakage claim, two train/serve skews, and a stale consensus curve that had inflated the headline margin by about half.

## 4. Results
Figures are generated by `uv run nflml figures` from the saved result files.

### 4.1 Accuracy (played QB/RB/WR with a consensus rank, walk-forward 2024-2026, n = 9,662)
![ladder](img/error_ladder.png)

| forecast | MAE | RMSE | Spearman |
|---|---|---|---|
| rolling average | 4.684 | 6.421 | 0.592 |
| Vegas-naive | 4.745 | 6.374 | 0.599 |
| calibrated consensus | 4.734 | 6.306 | 0.638 |
| simulator | 4.637 | 6.364 | 0.610 |
| 50/50 simulator + consensus | 4.610 | 6.214 | 0.634 |
| **stacker** | **4.473** | **6.149** | **0.640** |

Stacker vs calibrated consensus -0.262 [-0.288, -0.234]; vs blend -0.138 [-0.160, -0.116]; vs simulator -0.165 [-0.211, -0.120]. Details: [`results/stacker_v2.md`](results/stacker_v2.md).

The locked, pre-registered test (2022-2025, n = 13,592) found the simulator at MAE 4.776 vs 4.983 for consensus (-0.207 [-0.265, -0.148]) and the 2026 forward holdout (weeks 1-13) agreed; recalibrating the
consensus curve walk-forward halves the margin (-0.120 [-0.170, -0.070]). Narrative and figures in [`LAB_NOTEBOOK.md`](LAB_NOTEBOOK.md).

### 4.2 Where the error lives
![ablation](img/ablation.png)

Replacing stages with realized values (2021): simulated script -> true script lowers MAE 5.10 to 4.70; true roster adds almost nothing; true usage lowers it to 3.21; true catches and yards to 2.08; the remaining 2.1 is
touchdown/fumble luck and allocation noise. A LightGBM usage model did not beat the EWMA prior (share MAE 0.0504 vs 0.0504), so the large "usage" component is mostly unpredictable.

### 4.3 Intervals and play probability
![bands](img/band_calibration.png) ![pactive](img/p_active_calibration.png)

Conformal bands: 50.3 / 80.0 / 89.1 / 94.2% coverage at nominal 50 / 80 / 90 / 95 (raw simulator 39.8% at 50, 69.4% at 90). P(active): Brier 0.116 vs 0.189, AUC 0.912 vs 0.776; unconditional expected-points MAE
3.448 vs 3.821 (-0.374 [-0.418, -0.332]); the oracle that knows who plays reaches 2.838. Details: [`results/p_active.md`](results/p_active.md).

### 4.4 Teammate structure
![corr](img/role_correlations.png)

Without any fitted correlation the simulator reproduces realized role-pair residual correlations in sign and ordering but understates the strongest link (QB1-WR1 0.27 vs 0.41 [0.31, 0.50]); on 241 team-games it ties a copula fitted on realized data on the variogram score and is not distinguishable from independence at that sample size.

### 4.5 Prospects: athleticism versus draft capital
![prospects](img/prospects.png)

Pre-specified hypothesis (athletic testing adds value beyond draft capital) is not supported: RMSE 59.5 (capital) vs 60.3 (capital + athletic testing), +0.79 [-0.08, 1.67]; for picks after #100, +2.08 [0.68, 3.75]. Details and limits: [`results/prospects.md`](results/prospects.md).

### 4.6 Decisions
Start/sit accuracy (2024-2026): stacker 0.7585 vs calibrated consensus 0.7571 (+0.0013, CI [-0.0001, 0.0027]); lineup win rate vs consensus-lineup opponents about 0.50 for every forecaster. No decision edge is claimed.

## 5. QB bias, found and mostly fixed
Component diagnostics showed team-level passing was right but the starting QB received 84% of team passing in the simulator vs 95% in reality; fixes (empirical primary-QB share, position TD propensity, expected 2-point conversions) cut the held-out QB bias from -1.02 to -0.68 points ([`results/qb_bias.md`](results/qb_bias.md)).

## 6. Limitations
Exploratory results use seasons seen during development; QB/RB/WR only; reliance on free consensus; QB intervals slightly narrow; no demonstrated lineup edge; the 2026 holdout has at most six weeks, so its interval will be wide.

## 7. Reproducibility
`README.md` lists the commands; tests need only the data directory. Everything cited here can be regenerated from the saved tables with `uv run nflml <command>`.

## 8. Next
Tight ends and the unlisted-bucket model; feeding the learned play probability into the simulator's roster draws; draft/season-long projections; rookies as week-1 roster members via prospect priors; the live record.
