# nflml: a layered NFL game simulator for fantasy projections

Goal: predict QB/RB/WR fantasy outcomes with a **layered game simulator** (game script, then usage,
then efficiency) and prove it with a leak-proof walk-forward backtest against FantasyPros consensus (ECR).
Redraft PPR. Backtest-only until the 2027 season. Free data only (`nflreadpy`).

## Status: Phase 1 + Phase 2 (W1-W4) done: data, harness, baselines, and a working, calibrated, leak-checked layered simulator that does NOT yet beat consensus
- Data ingest to parquet with a pull-date + sha256 manifest (`NFLML_DATA_DIR`, default `%LOCALAPPDATA%\nflml`, kept out of OneDrive).
- PPR scorer that reproduces nflverse `fantasy_points_ppr` exactly (golden test).
- Point-in-time features (`features/pit.py`) with a perturbation leakage test: scrambling player stats and expected-points data from week 10 of 2021 onward leaves the rolling-feature rungs (`l0`, `xfp_rung`) byte-identical for all earlier rows. Vegas/ECR fits are guarded by split design plus tests that ECR is scraped before gameday.
- Baseline ladder: L0 rolling EWMA, xFP rolling (nflverse `ff_opportunity`), Vegas-naive (OLS on prior EWMA and implied team points), FantasyPros ECR (rank to points curve).
- Metrics: MAE, RMSE, per-week Spearman, week-clustered paired bootstrap.
- Splits: Vegas model fit 2013-2019, ECR curve fit 2020, **validation 2021**, **test 2022-2025 locked** (`--final`, run once).

## The simulator (Stages 1-3)
- **Stage 1 (game script):** Gaussian copula over negative-binomial team scores, mean = alpha x Vegas implied points; plays and dropback share are conditioned on the SIMULATED margin and total, so game-script correlation is emergent. Team TDs from an empirical points-to-TD table.
- **Stage 2 (usage):** targets and carries allocated by Dirichlet-multinomial around EWMA shares, with an "other" bucket (TEs etc.); concentration kappa is solved from training data by moments.
- **Stage 3 (efficiency):** catches Binomial, yards Gamma-sum around Beta/shrinkage-style rates, one shared offense efficiency shock per team-game. QB passing yards/TDs are derived from receivers (accounting identity); team TDs split pass/rush and allocated by simulated touches.
- Fit on 2013-2020, 1000 sims per game.

## Results (validation 2021, QB/RB/WR with ECR and a pre-game roster, n=3620)
| rung | MAE | RMSE | Spearman |
|---|---|---|---|
| L0 rolling EWMA | 5.185 | 6.851 | 0.520 |
| xFP rolling | 5.274 | 6.881 | 0.513 |
| Vegas-naive | 5.154 | 6.749 | 0.530 |
| FantasyPros ECR | 5.147 | 6.691 | 0.569 |
| Layered simulator (E[points given active], tuned) | 5.107 | 6.772 | 0.521 |

Paired week-clustered bootstrap, MAE difference (95% CI): sim - L0 = -0.078 [-0.154, -0.002] (significant); sim - Vegas-naive = -0.047 [-0.094, 0.003]; sim - ECR = -0.040 [-0.118, 0.034]. **The simulator beats rolling averages on point error and is statistically tied with Vegas-naive and consensus, but still ranks players worse than consensus (Spearman 0.521 vs 0.569).** It is the only rung that produces a full distribution: coverage 48.7% / 77.8% / 93.0% at nominal 50/80/95, CRPS 3.55.

These numbers were produced at commit `ee565d2` with a clean working tree (the result file records the SHA and data hashes). Priors (EWMA half-life 3, shrinkage strength 10) were tuned on 2019-2020 only with fit through 2018 (`nflml tune`); the gain was small (MAE 5.098 to 5.086 there), so priors are not the bottleneck.

## Where the error lives (oracle ablations, validation 2021, n=3620, `nflml ablate`)
Replace simulated stages with realized values and see how much error disappears (tuned defaults, 300 sims):
| scenario | MAE | Spearman |
|---|---|---|
| full simulation | 5.10 | 0.526 |
| + true team script (dropbacks, rushes, TDs) | 4.70 | 0.643 |
| + true roster (who played) | 4.69 | 0.678 |
| + true usage (targets, carries) | 3.21 | 0.828 |
| + true catches and yards | 2.08 | 0.910 |
Reading it: the game script explains about 0.4 of the 5.1 points of error and knowing who plays almost nothing on MAE (the universe is already conditioned on players who played); **usage (how the ball is split among players) is by far the largest lever (-1.5)**, then efficiency (-1.1); the remaining 2.1 is touchdown and fumble luck plus allocation noise. Next gains must come from better usage prediction (roles, matchup-conditioned shares), not tuning.

## Can usage be predicted better? (`nflml usage-eval`, `nflml backtest-sim --usage`)
A LightGBM usage model (pre-game features: three EWMA horizons of target/carry share, snap share, role rank, roster-relative share, spread/total/implied points) predicts a rostered player's target and carry share if he plays. Fit through 2018, scored on 2019-2020:
| | target share MAE | within-team Spearman | carry share MAE | within-team Spearman |
|---|---|---|---|---|
| EWMA prior | 0.0504 | 0.707 | 0.0515 | 0.823 |
| LightGBM usage model | 0.0504 | 0.712 | 0.0518 | 0.824 |
**Honest finding: no meaningful gain.** Pre-game information about usage is close to saturated, so the -1.5 MAE "usage lever" in the ablation is mostly unpredictable game-to-game noise (who happens to get the ball), not skill we are missing. End to end on 2021 the model moves simulator MAE from 5.107 to 5.092 and Spearman from 0.521 to 0.528 (within noise), so the simpler EWMA prior stays the default.

## Blending with consensus (`nflml stack`)
Simulator and ECR make partly independent errors. On 2021 (blend weights fit on 2020 with the simulator fit through 2019, so no validation tuning; the 50/50 average has no fitted parameters at all):
| forecast | MAE | RMSE | Spearman |
|---|---|---|---|
| FantasyPros ECR | 5.147 | 6.691 | 0.569 |
| Simulator | 5.107 | 6.772 | 0.521 |
| **50/50 simulator + ECR** | **5.049** | **6.609** | 0.559 |
| fitted blend (NNLS: sim .37, ECR .51, Vegas-naive .14) | 5.089 | 6.610 | 0.562 |
Paired week-clustered bootstrap, MAE vs ECR: 50/50 blend -0.098 [-0.138, -0.059]; fitted blend -0.058 [-0.093, -0.026]. **The blend beats consensus with a confidence interval that excludes zero**, the first result in the project that does. Caveat: shifting the simulator's samples to the blended mean keeps CRPS about the same (3.51 vs 3.55) but breaks calibration (95% interval coverage 83.8%); a recalibrated blended distribution is future work. Validation is one season (2021); the locked 2022-2025 test is still untouched.

## Joint structure (validation 2021, `nflml joint`)
Do teammates' outcomes co-move the way real ones do, without any correlation fitted by hand? Residual correlations (actual minus forecast mean, pooled across games; simulated side taken within game across sims):
| pair | simulated | realized (95% CI) |
|---|---|---|
| QB1-WR1 | 0.27 | 0.41 (0.31, 0.50) |
| QB1-WR2 | 0.21 | 0.30 (0.21, 0.40) |
| QB1-RB1 | 0.05 | 0.10 (-0.02, 0.21) |
| WR1-WR2 | -0.04 | -0.01 (-0.09, 0.08) |
| RB1-WR1 | -0.03 | 0.02 (-0.07, 0.13) |
The sign and ordering emerge from the game script and the QB-from-receivers identity, but the QB-WR1 link is understated (0.27 vs 0.41). On 241 complete QB1/RB1/WR1/WR2 team-games, the simulator ties a Gaussian copula whose correlations were fitted on realized 2019-2020 data (variogram score diff -0.009, CI -0.062 to 0.049; energy score slightly worse, +0.050, CI 0.015 to 0.084). Versus the shuffle ablation (independent players, same marginals) the variogram difference is -0.046 (CI -0.131 to 0.040): directionally better, but not distinguishable from independence at this sample size. Honest read: the emergent structure is right-signed and competitive with a fitted copula, not yet a proven edge.

**Audit trail (two defects caught by independent review, both fixed before these numbers):**
1. An earlier version defined the simulated roster from who recorded a stat line in the target game, leaking an outcome (absent players' shares flowed to those who played). It produced an apparent edge over ECR (MAE 5.069 vs 5.112) that vanished once the roster was built from the team's previous 6 games with p_active = appearance rate.
2. The first leak-free run joined player-games on (season, week, player_id) only, so players on two rosters were double-counted (n=3907 > 3827). The join now includes team and the runner asserts unique keys.

Stage 1 team-level (validated separately): simulated margin-vs-pass-share correlation -0.57 vs realized -0.53; mean simulated margin within 0.004 pts of the spread. Known miss: corr(points, dropbacks) -0.25 simulated vs -0.12 realized.

## Quickstart
```
uv sync
uv run nflml ingest
uv run nflml audit-ecr
uv run nflml backtest          # baseline ladder, validation split
uv run nflml backtest-stage1   # team-level game-script calibration
uv run nflml backtest-sim      # full simulator vs the ladder
uv run nflml ablate            # oracle-stage ablations
uv run nflml tune              # tune priors on 2019-2020 only
uv run nflml joint             # role-pair correlations, shuffle ablation, copula
uv run nflml usage-eval        # learned usage model vs EWMA prior (share level)
uv run nflml stack             # blend simulator with consensus
uv run pytest
```
## Known caveats
- The evaluation universe is players who recorded a stat line AND appeared in the team's previous 6 games (pre-game roster), applied to every rung. P(active) is a crude appearance rate; an injury-report model is future work.
- Copula rung uses the simulator's own marginals with a fitted dependence (not LightGBM marginals), to isolate dependence from marginal quality.
- Simulated PPR omits 2-pt conversions and special-teams TDs (about 0.06 pts/row).
- Efficiency shock sigma (0.12) is hand-set; the tuning sweep (0.06-0.2) showed no sensitivity.
- Rush-yard Gamma shape hit its lower clip (0.41): rush yardage is likely too heavy-tailed.
- ECR archive starts late 2020; weekly scrapes begin mid-October 2020 and miss week 1 of most seasons. Rows without ECR are dropped for every rung.
- Thursday games get no ECR (scrapes are Fridays), so they are dropped for every rung.
- `--final` refuses to re-run the TEST split unless `--force` is passed.
- ECR immutability verified against a Dec 2024 upstream snapshot (25,474 weekly rows, 0 changed). Wayback spot-check not done.
- Universe is players who recorded stats that week (survivorship), applied equally to all rungs.
