<p align="center"><img src="docs/img/logo.png" alt="Pylon" width="420"></p>

<p align="center">Calibrated, pre-registered NFL forecasting.<br>
Monte Carlo simulation, LightGBM and ridge stacking, conformal intervals, benchmarked against the Vegas line.</p>

<p align="center"><img src="docs/img/snapshot.gif" alt="Pylon dashboard: player forecasts with conformal ranges and simulated distributions, game models vs Vegas, and a simulated drive" width="88%"></p>

## What it does
- **Games.** Elo and ridge/LightGBM on play-by-play team features, scored against the Vegas closing line ([results](docs/results/games.md)).
- **Drives.** A play-level simulator fitted on play-by-play and tuned to the game model; the dashboard replays one drive and shows the odds ([results](docs/results/drive_sim.md)).
- **Players.** A layered simulator (script, usage, efficiency), a learned stack, P(active), and conformal intervals ([report](docs/REPORT.md)).
- **Rigor.** Leakage tests, locked seasons, forecasts archived with a SHA-256 before kickoff ([`forecasts/`](forecasts), [`configs/`](configs)).

## Results
Walk-forward, paired bootstrap 95% intervals.

| | |
|---|---|
| Game win probability, log loss (2018-2023) | Vegas 0.613, ridge 0.635, Elo 0.642. Locked 2025: ridge +0.022 behind Vegas (CI +0.001, +0.041) |
| Fantasy points, MAE (2024-2026) | stack **4.472** vs calibrated consensus 4.734 (-0.262, CI -0.288, -0.233) |
| Interval coverage at 50 / 80 / 90 / 95% | 50.5 / 80.1 / 89.2 / 94.2% |
| Who plays (AUC) | 0.912 vs 0.776 for appearance rate |
| Athleticism beyond draft slot | no (RMSE +0.79, CI -0.08, +1.67) |

Football features beat Elo but not Vegas; adding the line to them ties it and never beats it.

## Run it
```bash
uv sync
uv run nflml ingest && uv run nflml pbp --long
uv run nflml games-eval                      # game models vs Vegas
uv run nflml walkforward && uv run nflml stacker-v2-eval
uv run nflml drives && uv run nflml build-dashboard   # classic single-file dashboard: dashboard/dist/index.html
uv run nflml export-web && (cd web && npm install && npm run dev)   # the React interface (Node 20+), see web/README.md
uv run pytest
```
Package and CLI are named `nflml`. Data lives outside the repo (`NFLML_DATA_DIR`).

## Research results (exploratory; negative results included)
Write-up: [`docs/paper/paper.md`](docs/paper/paper.md). Each item links to its results file.
- Dynamic Bayesian team ratings: about as good as Elo as a forecaster, with calibrated predictions (two weakly identified hyperparameter scales are not calibrated in simulation) ([bayes_ratings](docs/results/bayes_ratings.md)).
- Market-free generative game simulator: failed its validation rule against ridge, not frozen ([games_v2](docs/results/games_v2.md)).
- Fourth-down decision model by dynamic programming, graded walk-forward against coaches, labelled model output not advice ([decisions_mdp](docs/results/decisions_mdp.md)).
- Learned play models: gradient boosting beats a neural ensemble beats the empirical tables; a small drive-level gain ([play_nn](docs/results/play_nn.md)).
- Participation and depth-chart features for usage: small gain, not servable for 2026 ([usage_v2](docs/results/usage_v2.md)).
- Starting-quarterback absence and his pass catchers: the pre-specified study fails its pre-trend check; a post hoc estimate is suggestive only ([qb_injury](docs/results/qb_injury.md)).

Extra commands: `nflml export-ratings`, `nflml decisions`, `nflml bayes-eval`, `nflml play-eval`, `nflml qb-injury`, `nflml usage-extra` (the model ones need `uv sync --extra ml`). Demo site: `bash scripts/build_demo.sh` ([setup](docs/application/REPO_ABOUT.md)).

## Live record
Frozen at git tags, archived before kickoff: players `prereg-2026-r2` (`scripts/weekly_forecast.sh`), games `prereg-games-2026` (`scripts/weekly_games.sh`). Score with `nflml score-week`, `nflml score-games`, `nflml games-status`.

## Limits
- Players: QB/RB/WR only (tight ends next), PPR only.
- The game models do not beat the Vegas closing line; the aim is calibrated, measured predictions.
- The drive model has no clock or defensive scoring, and the untuned model scores about 11% low in 2024-25.
- No lineup edge demonstrated.

MIT licensed. See [`docs/`](docs) for the full report, results and lab notebook.
