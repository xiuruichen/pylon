# Pylon: a calibrated, pre-registered NFL fantasy forecasting framework

*(The Python package and CLI are still named `nflml`; "Pylon" is the project name.)*

![dashboard](docs/img/dashboard.png)

**Pylon** forecasts weekly fantasy points for NFL quarterbacks, running backs and receivers. At its core is a **layered game simulator**
(game script, then who gets the ball, then what they do with it) in which teammates' outcomes co-move through the shared game script
instead of being correlated by hand. A learned stack combines it with free FantasyPros consensus, a learned **play-probability model**
adds injury and role information, and **conformal intervals** make the uncertainty honest. Everything is evaluated walk-forward against
leak-proof baselines, with locked test seasons, pre-registered holdouts, an immutable forecast archive and a run-provenance stamp on every result.

Free data only ([nflverse](https://nflverse.com) via `nflreadpy`, free FantasyPros archives). Redraft PPR. QB/RB/WR.

## Results at a glance
All numbers are walk-forward (each season is predicted from earlier seasons; the simulator is refit every year). Differences are paired,
week-clustered bootstrap 95% intervals. Full tables and caveats: [`docs/REPORT.md`](docs/REPORT.md).

| question | answer |
|---|---|
| Does the simulator beat consensus on point error? | **Yes, modestly.** Locked pre-registered test 2022-2025 (n = 13,592): MAE 4.776 vs 4.983, -0.207 [-0.265, -0.148]. About half of that margin is a stale consensus-to-points curve; against a fairly recalibrated consensus it is -0.120 [-0.170, -0.070]. |
| Does a learned stack do better? | **Yes.** 2024-2026 (n = 9,662): MAE **4.472** vs 4.734 for calibrated consensus (**-0.262 [-0.288, -0.233]**); rank correlation 0.641 vs 0.638 (it matches consensus at ranking). The four stacker designs I compared are statistically tied; the simplest (linear) is used. |
| Are the intervals honest? | **Yes.** Stack + conformal bands cover 50.5 / 80.1 / 89.2 / 94.2% at nominal 50 / 80 / 90 / 95. The simulator's raw 90% interval covered only 69%. |
| Can we predict who plays? | **Yes.** Learned P(active): AUC 0.912 vs 0.776 for appearance rate; unconditional expected-points error (0 when inactive) 3.45 vs 3.82 (-0.374 [-0.415, -0.332]). |
| Does athleticism (combine, physicals) predict rookie production beyond draft slot? | **No.** Walk-forward over 18 draft classes (n = 1,180): adding testing slightly *hurts* (RMSE +0.79 [-0.08, 1.67]); for picks after #100 it hurts (+2.08 [0.68, 3.75]). Draft slot alone explains ~38% of rookie-year variance. |
| Does the production pipeline reproduce the backtest when the future is hidden? | **Yes.** Mock-live replay of 2024-2025 weeks 5-18 (26 weeks with a scored consensus comparison, ~6,000 player-games): stack beats consensus -0.243 [-0.289, -0.185] and -0.282 [-0.316, -0.255], winning every one of the 26 scored weeks; 90% bands cover 89.0% / 87.8% ([`docs/results/replay.md`](docs/results/replay.md)). |
| Does any of this win fantasy lineups? | **Not demonstrably.** No forecaster, including a win-probability-optimized lineup, shows a measurable lineup win-rate edge over consensus (start/sit accuracy: stack 0.7699 vs 0.7688; lineup win rate 0.504 vs 0.500, CI includes zero). |

![accuracy](docs/img/error_ladder.png)

## What is novel
1. **Emergent teammate correlation.** QB, WR and RB outcomes are linked only through a simulated game script and the identity "QB passing = receivers' receiving". Without fitting a correlation, the simulator reproduces the sign and ordering of realized role-pair correlations (QB1-WR1 0.28 simulated vs 0.41 realized) and ties (variogram score) a Gaussian copula whose correlations were fitted on realized data.
2. **An error decomposition of fantasy scoring.** Replacing simulated stages with realized values shows where error lives: team script ~0.4 MAE, usage (who gets the ball) ~1.5, efficiency ~1.1, touchdown/fumble luck ~2.1 ([ablation figure](docs/img/ablation.png)). Learned usage models could not beat a simple EWMA prior, so most of "usage" is noise, not missed skill.
3. **Evaluation infrastructure treated as a first-class result.** Perturbation leakage tests, run-once locked test seasons, a pre-registered live holdout (`configs/`), an immutable forecast archive with SHA-256 (`forecasts/live/`), result files stamped with git SHA and data hashes, and an audit trail of defects found by independent review (a roster leak that had created a fake edge over consensus, a join that double-counted traded players, and two train/serve skews in the live path).
4. **Honest negatives.** Athleticism adds nothing beyond draft capital; extra stacker features and a gradient-boosted stacker add nothing; the simulator's lineup win probability optimizer does not win. These are reported, not buried.

## Live forecasting
`uv run nflml forecast --archive` simulates the next unplayed week from pre-kickoff information only and writes the dashboard's input. The unplayed-game
path is tested against the backtest path with hidden data (`tests/integration/test_live_consistency.py`), including exact equality of every input the
stacker and play-probability model consume. Week 13 of 2026 was archived before kickoff for two model versions; weeks 13-18 are pre-registered
(`configs/preregistration_2026_w13_w18.json`) and scored with `uv run nflml score-week`.

## Architecture
```mermaid
flowchart LR
  A[nflverse tables, FantasyPros ECR, Vegas lines] --> B[point-in-time features and rosters]
  B --> C[Stage 1 game script: copula scores, plays, pass rate]
  C --> D[Stage 2 usage: Dirichlet-multinomial targets and carries]
  D --> E[Stage 3 efficiency: catches, yards, TDs, QB derived from receivers]
  E --> F[simulated outcome distributions]
  F --> G[stacker: simulator + calibrated consensus + rank + form]
  H[P active model: injury, practice, role] --> I[expected points]
  G --> I
  G --> J[conformal bands]
  I --> K[dashboard and archived forecast]
  J --> K
```

## Reproduce
```bash
uv sync
uv run nflml ingest                                   # core nflverse tables to parquet (hash manifest)
uv run nflml ingest --tables combine,draft_picks,players,player_stats_early   # prospect-model tables
uv run nflml walkforward                              # annual-refit prediction table, 2020-2026
uv run nflml stacker-v2-eval                          # stack, conformal bands, unconditional forecast
uv run pytest                                         # 40+ tests: leakage, golden scoring, determinism, live-vs-backtest consistency
bash scripts/regen_all.sh                             # regenerate every simulation-dependent result and the figures (~5 min, clean tree)
```
**Game-result models.** `uv run nflml games-eval` (walk-forward, development 2018-2023, validation 2024, locked 2025 scored once) compares Elo and Model B (ridge and LightGBM on play-by-play team features, market-free and market-augmented) with the Vegas closing line: football features beat Elo but stay about 0.02 log loss behind Vegas, and adding the line never beats the line alone (`docs/results/games.md`). The live, pre-registered record (tag `prereg-games-2026`) is archived in `forecasts/games/` by `bash scripts/weekly_games.sh`; score it with `nflml score-games` and `nflml games-status`.

**Drive simulator (dashboard "Field" tab).** `uv run nflml pbp` (play-by-play, kept outside the raw manifest), `uv run nflml drive-eval --season 2025` (held-out validation against real drives), `uv run nflml drives` (simulate drives for the newest live forecast; the dashboard replays one and shows the outcome distribution). Model, validation and its known misses (the untuned model scores about 11% low in 2024-25; plays, yards and third-down conversion match): `docs/results/drive_sim.md`.

Other commands: `backtest`, `backtest-sim`, `ablate`, `joint`, `decisions`, `prospects`, `active-eval`, `qb-diag`, `forecast`, `score-week`, `figures`, `build-dashboard` (`uv run nflml --help`).
Data and run files live outside the repo (default `%LOCALAPPDATA%\nflml`; set `NFLML_DATA_DIR`).

## Limits, stated plainly
- Validation seasons were seen during development; only the 2022-2025 locked test and the 2026 weeks 13-18 holdout are confirmatory, and the former is spent.
- QB/RB/WR only (TE, kicker and defense are not modeled); redraft PPR only.
- The learned stack leans on free FantasyPros consensus; the simulator alone ranks players worse than consensus (Spearman 0.609 vs 0.638).
- No lineup or draft decision edge has been demonstrated; point-error gains did not translate into lineup win rate.
- QB intervals are slightly narrow (90% band covers 84.5% for QBs).

## Repository map
`src/nflml/` data ingest and schemas, point-in-time features and rosters, simulator (`models/sim/`), stackers and P(active) (`models/`), backtest and evaluation
(`backtest/`, `eval/`), live forecast (`forecast.py`), dashboard build. `tests/` leakage, golden, property, integration. `configs/` pre-registrations.
`forecasts/live/` immutable archive. `docs/` report, results write-ups, lab notebook (full chronological history), overnight ledger.
