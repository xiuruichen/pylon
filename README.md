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
| Layered simulator (E[points given active]) | 5.135 | 6.782 | 0.515 |

Paired week-clustered bootstrap, MAE difference (95% CI): sim - ECR = -0.012 [-0.094, 0.060]; sim - L0 = -0.051 [-0.125, 0.029]; sim - Vegas-naive = -0.019 [-0.071, 0.038]. **The simulator is statistically tied with the simple baselines and with consensus on point error, and ranks players worse than consensus (Spearman 0.515 vs 0.569).** It is the only rung that produces a full distribution: coverage 48.7% / 78.1% / 93.1% at nominal 50/80/95, CRPS 3.56.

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
uv run pytest
```
## Known caveats
- The evaluation universe is players who recorded a stat line AND appeared in the team's previous 6 games (pre-game roster), applied to every rung. P(active) is a crude appearance rate; an injury-report model is future work.
- Simulated PPR omits 2-pt conversions and special-teams TDs (about 0.06 pts/row).
- Efficiency shock sigma (0.12) and shrinkage strengths are hand-set, not yet tuned.
- Rush-yard Gamma shape hit its lower clip (0.41): rush yardage is likely too heavy-tailed.
- ECR archive starts late 2020; weekly scrapes begin mid-October 2020 and miss week 1 of most seasons. Rows without ECR are dropped for every rung.
- Thursday games get no ECR (scrapes are Fridays), so they are dropped for every rung.
- `--final` refuses to re-run the TEST split unless `--force` is passed.
- ECR immutability verified against a Dec 2024 upstream snapshot (25,474 weekly rows, 0 changed). Wayback spot-check not done.
- Universe is players who recorded stats that week (survivorship), applied equally to all rungs.
