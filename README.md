<p align="center"><img src="docs/img/banner.png" alt="PYLON: calibrated, pre-registered NFL forecasting" width="100%"></p>

<p align="center">
  <img alt="license MIT" src="https://img.shields.io/badge/license-MIT-8b7bff?style=flat-square&labelColor=09090b">
  <img alt="python 3.12" src="https://img.shields.io/badge/python-3.12-2ee6c2?style=flat-square&labelColor=09090b">
  <img alt="tests" src="https://img.shields.io/badge/tests-58%20passing-2ee6c2?style=flat-square&labelColor=09090b">
  <img alt="pre-registered" src="https://img.shields.io/badge/live%20record-pre--registered%20%2B%20SHA--256-ffc857?style=flat-square&labelColor=09090b">
  <img alt="data" src="https://img.shields.io/badge/data-free%20(nflverse)-4aa8ff?style=flat-square&labelColor=09090b">
</p>

<p align="center"><b>Pylon</b> simulates NFL games, drives and players, then measures itself against the Vegas line.<br>
Monte Carlo simulation, LightGBM and ridge stacking, conformal intervals, walk-forward validation, hashed forecasts archived before kickoff.</p>

<p align="center"><img src="docs/img/field.gif" alt="A simulated Bengals drive replayed on the dot-matrix field" width="92%"></p>
<p align="center"><sub>The Field tab replaying one simulated drive: LED scoreboard with the simulator's projection and win probability, the drive ribbon (plays over the expected-points curve), chalk routes with target probabilities, and a banner at each result. The play-level model is fitted on play-by-play and tuned to the game simulator; the replay is one draw of thousands.</sub></p>

*(The Python package and CLI are named `nflml`; "Pylon" is the project name.)*

## What it does
| layer | what | where |
|---|---|---|
| **Game results** | Elo and ridge/LightGBM models on play-by-play team features (EPA, success rate, QB form, rest, weather), market-free and market-augmented, vs the Vegas closing line | [`docs/results/games.md`](docs/results/games.md) |
| **Drives** | play-level simulator (downs, distances, 4th-down policy, penalties, field goals) fitted on 2016+ play-by-play, validated on held-out seasons | [`docs/results/drive_sim.md`](docs/results/drive_sim.md) |
| **Players** | layered game simulator (script, usage, efficiency) with emergent teammate correlation, a learned stack with calibrated consensus, learned P(active), conformal bands | [`docs/REPORT.md`](docs/REPORT.md) |
| **Prospects** | does athleticism predict rookie production beyond draft slot? (no) | [`docs/results/prospects.md`](docs/results/prospects.md) |
| **Rigor** | perturbation leakage tests, locked test seasons, pre-registered live record, immutable SHA-256 archive, provenance stamps | [`forecasts/`](forecasts), [`configs/`](configs) |

<p align="center"><img src="docs/img/forecast.png" alt="Forecast tab: per-player stacks, ranges and distributions for the Bengals game" width="92%"></p>

## Results at a glance
Everything is walk-forward (each season predicted from earlier seasons). Differences are paired, clustered bootstrap 95% intervals.

| question | answer |
|---|---|
| Can football features predict game results? | **Better than Elo, not better than Vegas.** Log loss 2018-2023: Vegas 0.613, ridge (market-free) 0.635, Elo 0.642. Locked 2025 (272 games, scored once): ridge +0.022 behind Vegas (CI +0.001 to +0.041). Adding the line to the features ties Vegas but never beats it. |
| Does the simulator beat consensus on fantasy points? | **Yes, modestly.** Locked test 2022-2025 (n = 13,592): MAE 4.776 vs 4.983 (-0.207 [-0.265, -0.148]); against a fairly recalibrated consensus -0.120 [-0.170, -0.070]. |
| Does a learned stack do better? | **Yes.** 2024-2026 (n = 9,662): MAE **4.472** vs 4.734 for calibrated consensus (-0.262 [-0.288, -0.233]). It ties consensus at ranking (Spearman 0.641 vs 0.638). |
| Are the intervals honest? | **Yes.** Conformal bands cover 50.5 / 80.1 / 89.2 / 94.2% at nominal 50 / 80 / 90 / 95. The raw simulator's 90% interval covered 69%. |
| Can we predict who plays? | **Yes.** P(active) AUC 0.912 vs 0.776 for appearance rate. |
| Does the drive model match real drives? | **Mostly.** Plays, yards and third-down conversion by distance match 2023-2025; the untuned model scores about 11% low in 2024-25 (touchdown rate 21.7% vs 24.5-25.0%), absorbed by a per-offense calibration. |
| Does athleticism predict rookie output beyond draft slot? | **No.** Adding combine testing slightly hurts (RMSE +0.79 [-0.08, 1.67]). |
| Does any of this win fantasy lineups? | **Not demonstrably.** Lineup win rate 0.504 vs 0.500, CI includes zero. |

<p align="center"><img src="docs/img/error_ladder.png" alt="Fantasy point error ladder" width="48%"> <img src="docs/img/band_calibration.png" alt="Conformal band calibration" width="48%"></p>

## What is novel
1. **Emergent teammate correlation.** QB, WR and RB outcomes are linked only through a simulated game script and the identity "QB passing = receivers' receiving". Without fitting a correlation, the simulator reproduces the sign and ordering of realized role-pair correlations and ties a Gaussian copula fitted on realized data.
2. **An error decomposition of fantasy scoring.** Replacing simulated stages with realized values shows where error lives: team script about 0.4 MAE, usage about 1.5, efficiency about 1.1, touchdown and fumble luck about 2.1.
3. **Evaluation as a first-class result.** Perturbation leakage tests, run-once locked seasons, a pre-registered live record, an immutable forecast archive, and an audit trail of defects found by review (a roster leak that had created a fake edge over consensus, a join that double-counted traded players, train/serve skew in the live path, a `.gitignore` rule that hid source files from the frozen tag).
4. **Honest negatives, reported not buried.** Football features do not beat the market; athleticism adds nothing beyond draft capital; extra stacker features add nothing; the lineup optimizer does not win.

## Live, pre-registered record
Forecasts are frozen at git tags and archived with a SHA-256 **before kickoff**; only games that kick off after the archive are scored.
- Players: tag `prereg-2026-r2`, config `configs/preregistration_2026_w13_w18.json`, archive `forecasts/live/`, script `scripts/weekly_forecast.sh`.
- Games: tag `prereg-games-2026`, config `configs/preregistration_games_2026.json`, archive `forecasts/games/`, script `scripts/weekly_games.sh`. Week 13 of 2026 is archived. Score with `nflml score-games` and `nflml games-status`; the interval will be wide for a few weeks and is reported whatever it shows.

## Architecture
```mermaid
flowchart LR
  A[nflverse tables, play-by-play, FantasyPros ECR, Vegas lines] --> B[point-in-time features]
  B --> C[Elo and ridge / LightGBM game models]
  B --> D[drive model: play-level, fitted on play-by-play]
  B --> E[layered player simulator: script, usage, efficiency]
  D -- calibrated to --> E
  E --> F[stacker with calibrated consensus]
  G[P active model] --> H[expected points]
  F --> H
  F --> I[conformal bands]
  C --> J[archived, hashed forecasts vs Vegas]
  H --> K[dashboard: forecast, field, track record]
  I --> K
  D --> K
```

## Reproduce
```bash
uv sync
uv run nflml ingest                         # core nflverse tables to parquet (hash manifest)
uv run nflml pbp --long                     # slim play-by-play for the game and drive models
uv run nflml games-eval                     # Elo and Model B vs Vegas, walk-forward
uv run nflml walkforward                    # annual-refit player prediction table
uv run nflml stacker-v2-eval                # stack, conformal bands, unconditional forecast
uv run nflml drive-eval --season 2025       # drive model vs real drives
uv run pytest                               # leakage, golden, determinism, live-vs-backtest consistency
uv run nflml drives && uv run nflml build-dashboard   # simulate drives, build dashboard/dist/index.html (standalone)
```
Other commands: `backtest`, `ablate`, `joint`, `decisions`, `prospects`, `active-eval`, `forecast`, `score-week`, `figures` (`uv run nflml --help`). Data and run files live outside the repo (default `%LOCALAPPDATA%\nflml`; set `NFLML_DATA_DIR`). Play-by-play is kept apart from the raw manifest so frozen runs stay reproducible.

## Limits, stated plainly
- Validation seasons were seen during development; only the locked test seasons and the live record are confirmatory, and the 2022-2025 player test is spent.
- Players: QB/RB/WR only (tight ends are next); redraft PPR only. The drive model has no clock, 2-point tries or defensive scoring, and the opponent defense enters only through the game simulator.
- The football game models do not beat the Vegas closing line. The goal is calibrated, measured predictions and a transparent comparison.
- No lineup or draft decision edge has been demonstrated; point-error gains did not translate into lineup win rate.

## Repository map
`src/nflml/` ingest, point-in-time features, simulators (`models/sim/`, `drive.py`), game models (`models/elo.py`, `models/game_gbm.py`, `backtest/team_games.py`, `backtest/games_eval.py`), stackers and P(active), live forecasts (`forecast.py`, `game_forecast.py`), dashboard build. `dashboard/index.html` the dot-matrix dashboard (single file). `tests/` leakage, golden, property, integration. `configs/` pre-registrations. `forecasts/` immutable archives. `docs/` report, result write-ups, lab notebook. `web/` an unfinished React/three.js prototype.

Licensed under the [MIT License](LICENSE).
