# Lab notebook (chronological)

This is the original running README, kept as the research diary. It records every stage in order, including numbers that were later corrected or superseded (for example the first MAE headline versus ECR, which was revised once ECR's rank-to-points curve was recalibrated). For the current, calibrated summary read the top-level README and `docs/REPORT.md`.

---

# Pylon (package `nflml`): a layered NFL game simulator for fantasy projections

Goal: predict QB/RB/WR fantasy outcomes with a **layered game simulator** (game script, then usage,
then efficiency) and prove it with a leak-proof walk-forward backtest against FantasyPros consensus (ECR).
Redraft PPR. Backtest-only until the 2027 season. Free data only (`nflreadpy`).

## Status: MVP complete and evaluated on the locked test: the layered simulator beats consensus on point error (2022-2025) but not on ranking or lineup decisions
- Data ingest to parquet with a pull-date + sha256 manifest (`NFLML_DATA_DIR`, default `%LOCALAPPDATA%\nflml`, kept out of OneDrive).
- PPR scorer that reproduces nflverse `fantasy_points_ppr` exactly (golden test).
- Point-in-time features (`features/pit.py`) with a perturbation leakage test: scrambling player stats and expected-points data from week 10 of 2021 onward leaves the rolling-feature rungs (`l0`, `xfp_rung`) byte-identical for all earlier rows. Vegas/ECR fits are guarded by split design plus tests that ECR is scraped before gameday.
- Baseline ladder: L0 rolling EWMA, xFP rolling (nflverse `ff_opportunity`), Vegas-naive (OLS on prior EWMA and implied team points), FantasyPros ECR (rank to points curve).
- Metrics: MAE, RMSE, per-week Spearman, week-clustered paired bootstrap.
- Splits: Vegas model fit 2013-2019, ECR curve fit 2020, **validation 2021**, **test 2022-2025 locked** (`--final`, run once).

## Final locked-test results (pre-registered; 2022-2025, n=13,592 player-games, `nflml final`)
Run once at commit `63bc99b` (clean tree) from the frozen `configs/preregistration.json`: simulator fit through 2021, no refit during the test years, 1000 sims per game. Raw output: `docs/results/final_test_2022_2025.json`.

| forecast | MAE | RMSE | Spearman |
|---|---|---|---|
| FantasyPros ECR | 4.983 | 6.481 | **0.627** |
| rolling EWMA | 4.826 | 6.556 | 0.577 |
| Vegas-naive | 4.837 | 6.494 | 0.583 |
| **Simulator** | **4.776** | 6.486 | 0.594 |
| 50/50 simulator + ECR | 4.793 | **6.357** | 0.622 |
| control: 50/50 Vegas-naive + ECR | 4.852 | 6.396 | 0.615 |

Paired week-clustered bootstrap on MAE (95% CI): **simulator vs ECR -0.207 [-0.265, -0.148]**; simulator vs rolling EWMA -0.050 [-0.080, -0.022]; simulator vs Vegas-naive -0.061 [-0.086, -0.036]; 50/50 blend vs ECR -0.189 [-0.218, -0.163]; blend vs Vegas+ECR control -0.059 [-0.071, -0.046]; blend vs simulator alone +0.017 [-0.012, 0.047] (no gain from blending on the test). The simulator beats ECR on MAE in each of the four seasons (2022: 4.91 vs 5.03, 2023: 4.71 vs 4.87, 2024: 4.75 vs 5.03, 2025: 4.73 vs 5.00).

**What the test supports:** on point error the simulator beats consensus and every simple baseline, with confidence intervals that exclude zero, on four held-out seasons. **What it does not support:** a ranking or decision edge. ECR ranks players better (Spearman 0.627 vs 0.594) and wins start/sit (0.752 vs simulator 0.739, CI of the difference -0.013 [-0.016, -0.010]; the blend 0.750, -0.002 [-0.004, -0.001]). Across 744 team-weeks of lineups against ECR-lineup opponents, nobody beats ECR: lineup points ECR 81.45, blend 81.33, simulator 80.93; the win-probability-optimized lineup is worse (-0.86 pts, CI [-1.51, -0.22]). Caveat on the MAE comparison: ECR is converted to points with a one-parameter-per-position rank-to-points curve fit on 2020, so part of ECR's higher MAE is calibration rather than information; the rank metrics (where ECR wins) are the cleaner comparison of information content.

The test is now spent for model selection: any further model change must be confirmed on new data (see the 2026 forward holdout below). **Read the calibration caveat below before quoting the -0.207 figure: about half of it is ECR curve staleness.**

## 2026 forward holdout (pre-registered; weeks 1-13 of the live 2026 season, n=2,509, `nflml final --config configs/preregistration_2026.json`)
Same frozen model, run once at commit `96a17e0` (clean tree) from `configs/preregistration_2026.json`, committed before the run. Raw output: `docs/results/final_preregistration_2026.json`.
| forecast | MAE | RMSE | Spearman | start/sit accuracy |
|---|---|---|---|---|
| FantasyPros ECR (2020-curve) | 5.050 | 6.483 | 0.627 | 0.759 |
| rolling EWMA | 4.749 | 6.518 | 0.588 | 0.741 |
| Vegas-naive | 4.790 | 6.471 | 0.599 | 0.742 |
| Simulator | 4.732 | 6.487 | 0.594 | 0.749 |
| 50/50 simulator + ECR | 4.793 | 6.344 | 0.628 | 0.759 |
MAE differences (95% CI): simulator vs ECR -0.318 [-0.477, -0.155]; **simulator vs rolling EWMA -0.017 [-0.058, 0.023] (a tie in 2026)**; simulator vs Vegas-naive -0.058 [-0.106, -0.009]; blend vs simulator +0.061 [-0.021, 0.142] (blending no help). Start/sit: simulator vs ECR -0.010 [-0.019, -0.001]; blend ties ECR. 144 lineup matchups: no forecaster separates from ECR (win rates 0.49-0.53, wide intervals). The 2026 result replicates the 2022-2025 pattern: error edge over ECR, no ranking or decision edge, and a much smaller edge over simple baselines than over ECR.

## Calibration caveat on the "beats consensus" MAE claim (exploratory, post-hoc; `nflml ecr-calib`, `nflml paired-calib`)
The ECR rank-to-points curve in the pre-registered ladder was fit once, on 2020, and is biased high in later seasons (mean error +0.55 to +1.04 points, 2022-2026). Refitting it walk-forward (each season uses only earlier seasons' ECR) lowers pooled ECR MAE from 4.969 to 4.859, nearly the rolling-average baseline (4.828). Row-level predictions for the frozen simulator on 2022-2026 (n=16,101; saved to the data directory as parquet) against that calibrated ECR:
| forecast | MAE | RMSE | Spearman |
|---|---|---|---|
| ECR, fixed 2020 curve | 4.993 | 6.481 | 0.627 |
| ECR, walk-forward curve | 4.885 | 6.432 | 0.627 |
| rolling EWMA | 4.814 | 6.550 | 0.578 |
| Simulator | 4.765 | 6.482 | 0.593 |
| 50/50 simulator + walk-forward ECR | 4.748 | 6.345 | 0.622 |
MAE differences (95% CI): **simulator vs calibrated ECR -0.120 [-0.170, -0.070]** (about half the fixed-curve gap of -0.228); simulator vs rolling EWMA -0.049 [-0.076, -0.023]; calibrated blend vs calibrated ECR -0.137 [-0.161, -0.111]; calibrated blend vs simulator alone -0.017 [-0.043, 0.009]. **Corrected reading:** roughly half of the headline MAE margin over ECR was an uncalibrated-baseline artifact. The simulator still beats a fairly calibrated ECR on MAE, and beats a rolling average by about 0.05 points, but ECR keeps a clear ranking lead (Spearman 0.627 vs 0.593) and wins start/sit. This analysis was run after seeing the test results and is exploratory.

## Stacker v1: the production point forecast (exploratory, walk-forward on saved out-of-sample predictions, `nflml stacker-eval`)
After the locked test, I saved the frozen simulator's row-level predictions for 2022-2026 and evaluated learned combinations walk-forward (each season's model is trained only on earlier seasons). Four designs were declared in advance with a fixed selection rule (lowest mean MAE on held-out 2024-2025), then confirmed on 2026: A) per-position linear on simulator + calibrated ECR; B) A + rolling form + Vegas-naive; C) LightGBM on those plus ECR rank and game lines; D) per-position linear on simulator, calibrated ECR, ECR rank and rolling form. Mean 2024-2025 MAE: A 4.661, B 4.657, C 4.622, **D 4.618 (selected)**.
| forecast (2024-2026, n=9,137) | MAE | RMSE | Spearman |
|---|---|---|---|
| calibrated ECR (walk-forward curve) | 4.879 | 6.414 | 0.623 |
| rolling EWMA | 4.772 | 6.529 | 0.579 |
| simulator | 4.733 | 6.456 | 0.594 |
| 50/50 simulator + calibrated ECR | 4.725 | 6.321 | 0.620 |
| **stacker v1 (D)** | **4.610** | **6.268** | **0.627** |
MAE differences (95% CI): stacker vs calibrated ECR **-0.268 [-0.295, -0.240]**; vs 50/50 blend -0.114 [-0.131, -0.097]; vs simulator -0.122 [-0.162, -0.083]; vs rolling EWMA -0.162 [-0.209, -0.117]. 2026 confirmation: stacker 4.600 vs blend 4.712, simulator 4.726, calibrated ECR 4.860. **The stacker ranks players at least as well as consensus (Spearman 0.627 vs 0.623) while cutting error.** Decisions (504 team-weeks vs calibrated-ECR lineups): start/sit accuracy 0.7585 vs 0.7571 for ECR (+0.0013, CI [-0.0001, 0.0027]); lineup points +0.18 (CI [-0.18, 0.59]); win rate 0.502 vs 0.504. **Still no demonstrable lineup win-rate edge**; head-to-head outcomes are dominated by luck at this sample size. Caveats: post-hoc and exploratory (2022-2026 were already seen); four designs were compared (selection rule fixed in advance, reported in full); the learned weights are only as stable as the saved predictions they were trained on.

## Live forecasting (`nflml forecast`)
![dashboard](docs/img/dashboard.png)

`nflml forecast` simulates the next unplayed week from information available before kickoff: Vegas lines, recent usage, rosters from recent appearance rates, free FantasyPros consensus, and the stacker. It writes `dashboard/data/forecast_<season>_w<week>.json`, which the dashboard (`dashboard/index.html`) renders. The unplayed-game code path is verified by `tests/integration/test_live_consistency.py`: hiding every 2026 week-12 result and forecasting it live reproduces the backtest path (identical pre-game features; simulated means within Monte Carlo noise). Injury-report overrides (Out = 0, Doubtful = 0.1, Questionable = 0.75 chance of playing) are a live-only heuristic that is not backtested.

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
**Honest finding: no meaningful gain.** From the pre-game box-score and snap features available here, usage is close to saturated, so the -1.5 MAE "usage lever" in the ablation looks mostly like game-to-game noise rather than skill we are missing. Injury-report and depth-chart information was not tested. End to end on 2021 (clean tree, commit `1a9de01`) the model moves simulator MAE from 5.107 to 5.092 and Spearman from 0.521 to 0.528 (within noise), so the simpler EWMA prior stays the default.

## Blending with consensus (`nflml stack`)
All blend, decision and usage tables below were reproduced at commit `1a9de01` with a clean working tree (result files record the SHA and data hashes).

Simulator and ECR make partly independent errors. On 2021 (the fitted blend's weights come from 2020 with the simulator fit through 2019; the 50/50 average has no fitted parameters). Control blends average ECR with each *baseline* instead, to test whether the gain is specific to the simulator:
| forecast | MAE | RMSE | Spearman |
|---|---|---|---|
| FantasyPros ECR | 5.147 | 6.691 | 0.569 |
| Simulator | 5.107 | 6.772 | 0.521 |
| **50/50 simulator + ECR** | **5.049** | **6.609** | 0.559 |
| fitted blend (NNLS: sim .37, ECR .51, Vegas-naive .14) | 5.089 | 6.610 | 0.562 |
| control: 50/50 Vegas-naive + ECR | 5.097 | 6.633 | 0.560 |
| control: 50/50 rolling EWMA + ECR | 5.088 | 6.653 | 0.553 |
| control: 50/50 xFP + ECR | 5.136 | 6.667 | 0.552 |
Paired week-clustered bootstrap on MAE: 50/50 simulator blend vs ECR -0.098 [-0.139, -0.061]; vs the Vegas-naive control -0.048 [-0.075, -0.024]; vs the rolling-average control -0.039 [-0.075, -0.003]. **On point error, blending the simulator with consensus beats consensus, and beats blending consensus with any simple baseline, so the simulator carries information consensus and the baselines lack.** About half of the raw gain over ECR is generic averaging (the Vegas control already gets -0.050), and some is bias cancellation: the ECR rank-to-points curve is biased high for QB/WR (+0.65 / +0.50 pts) while the simulator is biased low for QB (-1.21), so the average cancels part of both. The blend ranks players slightly *below* ECR (Spearman 0.559 vs 0.569), and shifting simulator samples to the blended mean keeps CRPS (3.51 vs 3.55) but breaks calibration (95% coverage 83.8%); a recalibrated blended distribution is future work.

## Decisions (`nflml decisions`): start/sit accuracy and lineup win rate
Pairwise start/sit accuracy: among same-position pairs in a week, how often a forecast orders them as actual scoring did (2021). Then 12 teams snake-draft QB/RB/WR from the preseason FantasyPros redraft ranking (a stand-in for ADP; no free ADP archive exists), set 1 QB / 2 RB / 2 WR / 1 FLEX each week by each forecaster, and play ECR-lineup opponents (204 team-weeks).
| forecast | start/sit accuracy | gap >= 5 pts | lineup points | win rate |
|---|---|---|---|---|
| ECR | 0.732 | 0.807 | 83.09 | 0.495 |
| 50/50 simulator + ECR | 0.729 | 0.802 | 83.06 | 0.495 |
| control: 50/50 Vegas-naive + ECR | 0.730 | 0.803 | 82.89 | 0.490 |
| rolling EWMA | 0.717 | 0.786 | 82.38 | 0.495 |
| Simulator | 0.718 | 0.787 | 81.89 | 0.495 |
| Simulator, win-probability-optimized lineups | n/a | n/a | 82.32 | 0.495 |
Simulator alone is worse than ECR on start/sit (-0.014, CI [-0.019, -0.009]) and on lineup points (-1.19, CI [-2.34, -0.05]); the blend ties ECR. **No forecaster, including the win-probability optimizer, shows a measurable lineup win-rate edge on one validation season (204 team-weeks).** Point-error gains from blending have not translated into better decisions. Lineups are conditional on playing, so P(active) skill is not tested here.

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
uv run nflml stack             # blend simulator with consensus, plus control blends
uv run nflml decisions         # start/sit accuracy and lineup win rates
uv run nflml final             # ONE-SHOT pre-registered evaluation (locked after first run)
uv run nflml ecr-calib         # ECR curve-staleness diagnostic
uv run nflml paired-calib      # frozen simulator vs walk-forward-calibrated ECR (exploratory)
uv run nflml stacker-eval      # walk-forward stacker designs on saved predictions
uv run nflml forecast          # live forecast for the next unplayed week
uv run nflml build-dashboard   # standalone dashboard/dist/index.html (open it directly; data is inlined)
uv run pytest
```
## Evaluation hygiene
- The locked 2022-2025 test split is untouched. `configs/preregistration.json` freezes the headline forecasts, controls, metrics and settings; `tracking/locks.py` makes the simulator refuse test seasons unless `allow_test=True`, and the baseline runner refuses a second `--final`.
- Validation 2021 has been evaluated roughly nine times across model variants in this project; treat 2021 differences as exploratory. Only the locked test, run once from the pre-registered config, supports a confirmatory claim.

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
