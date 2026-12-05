# Project facts (third person, for the applicant to adapt)

This file is factual material only. It contains no first-person narrative on purpose: application essays, "what I learned" sections and descriptions of the
applicant's own role must be written by the applicant in their own words, and any AI-assistance disclosure should follow each program's stated policy.

## One-paragraph summary
Pylon (Python package and CLI: `nflml`) is an open-source, free-data forecasting framework for weekly NFL fantasy football points (quarterbacks, running backs, receivers; redraft PPR scoring). A three-stage
game simulator (game script, usage, efficiency) produces outcome distributions whose teammate correlations emerge from the shared simulated game; a learned stack combines it with
free FantasyPros consensus; a learned play-probability model adds injury and role information; conformal intervals calibrate uncertainty. It is evaluated walk-forward against leak-proof
baselines, with locked test seasons, a pre-registered live holdout, an immutable SHA-256 forecast archive and provenance stamps on every result.

## Key results (all with 95% bootstrap intervals; see docs/REPORT.md)
- Stack vs calibrated FantasyPros consensus, played players with a consensus rank, walk-forward 2024-2026 (n = 9,662): MAE 4.472 vs 4.734, difference -0.262 [-0.288, -0.233]; rank correlation 0.641 vs 0.638.
- Locked, pre-registered test 2022-2025 (n = 13,592): simulator MAE 4.776 vs 4.983 for consensus (-0.207 [-0.265, -0.148]); about half of that margin is a stale consensus-to-points curve (against a recalibrated consensus: -0.120 [-0.170, -0.070]).
- Interval calibration: coverage 50.5 / 80.1 / 89.2 / 94.2% at nominal 50 / 80 / 90 / 95 (the simulator's raw 90% interval covered 69%).
- Play probability: AUC 0.912 vs 0.776 for appearance rate; unconditional expected-points MAE 3.448 vs 3.821.
- Prospects (pre-specified hypothesis): combine athletic testing adds no predictive value for rookie-year production beyond draft slot (RMSE +0.79 [-0.08, 1.67]; picks after #100 +2.08 [0.68, 3.75]).
- Negative results reported: no demonstrable lineup win-rate edge; learned usage model and extra stacker features did not help.

## What makes the methodology unusual for a student project
Pre-registration, locked test seasons that refuse re-runs, an immutable forecast archive, leakage perturbation tests, an audit trail of defects found and fixed (including one that had produced a fake edge), and results reproduced at clean commits.

## Tools and assistance (factual)
Python, polars, DuckDB-free parquet pipeline, NumPy/SciPy, LightGBM, scikit-learn, matplotlib; data from nflverse (`nflreadpy`) and FantasyPros archives. The code, experiments and documentation in this repository were
produced with an AI coding assistant (Claude Code) working under the applicant's direction. Programs differ on how this should be described; the applicant should state it accurately in their own words.

## Dated contribution log (to be edited by the applicant)
| date | decision or work | made by |
|---|---|---|
| 2026-12-04 | Project concept: an NFL machine-learning framework combining football interest with rigorous modeling, for use in application portfolios and for fantasy football | applicant |
| 2026-12-04 | Constraints: free data only; redraft PPR 10-12 team leagues; QB/RB/WR first; backtest before live use; a modern dashboard with retro dot-matrix styling (reference screenshots supplied) | applicant |
| 2026-12-04 | Centerpiece chosen from three proposed approaches (layered game simulator, with a copula model as baseline) | applicant selected, assistant proposed |
| 2026-12-04 | Design, implementation, tests, experiments, documentation, dashboard | assistant, under the applicant's direction |
| 2026-12-04 | Choice to use leftover time on live-season test infrastructure with mocks and rigorous backtests | applicant |
| 2026-12-04 | Pre-registrations and locked-test protocol | assistant proposed, applicant approved the plan |
| (add) | the applicant's own analysis, reading, interpretation, presentation and any code they write | applicant |
