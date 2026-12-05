# Reproducibility: what was checked, and what the frozen tags contain

## 1. The frozen forecasting code: `prereg-2026-r1` versus `prereg-2026-r2`
Weeks 14-18 are forecast from tag `prereg-2026-r2`. Its `src/` and dependency differences from `prereg-2026-r1` (verified with `git diff --stat prereg-2026-r1 prereg-2026-r2 -- src pyproject.toml uv.lock`):

| file | change | feeds a forecast? |
|---|---|---|
| `src/nflml/models/sim/player_engine.py` | one line: the primary-QB share draw array is sorted (draw order only; makes simulations bit-reproducible) | draw order only, no statistical change |
| `src/nflml/forecast.py` | `forecast_week` split into `forecast_core` (training rows and residual pool passed in) plus a thin wrapper; behaviour for live use unchanged | refactor, same inputs and outputs |
| `src/nflml/backtest/live_score.py` | scoring only (persists rows, pooled scorer, legacy-v1 handling) | no |
| `src/nflml/replay.py`, `figures.py`, `dashboard_build.py`, `cli.py` | new or extended tooling | no |
| `pyproject.toml`, `uv.lock` | adds matplotlib and its dependencies only (contourpy, cycler, fonttools, kiwisolver, pillow, pyparsing, python-dateutil, tzdata) | no |

Locked versions of the libraries a forecast uses are identical in both tags: numpy 2.5.5, polars 2.2.0, scipy 1.18.1, lightgbm 4.7.0, scikit-learn 1.9.1, pandera 0.36.0, pyarrow 26.0.1.
`prereg-2026-r1` itself is the original `prereg-2026` plus the six source files a `.gitignore` rule had hidden (`src/nflml/data/*`); see the addendum in `configs/`.
Note: evaluation commands (`active-eval`, `stacker-v2-eval`, `prospects`) at `prereg-2026-r2` crash on a brand-new data directory because the `runs/` folder was not created until commit `fb67ad5`. Forecasting from `r2` is unaffected (it only reads the saved tables and writes to the repo).

## 2. Clean-clone reproduction (commit `fb67ad5`)
A fresh clone, a fresh virtual environment and an empty data directory; `ingest` (core and prospect tables) then `walkforward` (48,367 rows, clean stamp), `active-eval`, `stacker-v2-eval`, `prospects`, `pytest` (42 passed) and a Week 13 forecast all run end to end.
The first attempt failed and exposed two defects (hidden source files; `runs/` not created), both fixed and covered by tests.

| quantity | documented | clean clone |
|---|---|---|
| stack MAE / consensus MAE, 2024-2026 | 4.472 / 4.734 | 4.472 / 4.734 |
| difference (95% CI) | -0.262 [-0.288, -0.233] | -0.262 [-0.288, -0.234] |
| 90% band coverage | 0.892 | 0.892 |
| P(active) AUC | 0.912 | 0.912 |
| unconditional MAE, P(active) vs appearance rate | 3.548 vs 3.960 | 3.548 vs 3.960 |
| stack x P(active) vs stack x rate, difference | -0.374 [-0.415, -0.332] | -0.374 [-0.417, -0.332] |
| start/sit accuracy, stack | 0.7699 | 0.7699 |
| prospects RMSE, capital vs capital + testing | 59.51 vs 60.31, +0.79 [-0.08, 1.67] | identical |

Point estimates match exactly (the simulation is deterministic given the data); bootstrap interval endpoints moved by at most 0.002 because the clone downloaded a fresh copy of the nflverse tables.

## 3. What is and is not bit-reproducible
- Simulations, the table, and every evaluation are deterministic given the raw tables (tests: `tests/integration/test_determinism.py`).
- The archived forecasts in `forecasts/live/` were generated before the draw-order fix and cannot be regenerated bit for bit (only up to Monte Carlo noise); their SHA-256 values are the record.
- Raw tables are downloaded live from nflverse and FantasyPros archives; later downloads can contain corrections, so the manifest in each result file records the hashes used.
