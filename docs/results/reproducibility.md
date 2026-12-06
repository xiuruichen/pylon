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

## 4. Clean-clone reproduction at commit `51baa10` (after chunks 1 to 9)
`scripts/clean_clone_check.sh`: a fresh clone from GitHub, a fresh environment (`uv sync`, core dependencies only), an empty data directory, then `ingest`, `pbp --long`, `pytest` and `games-eval --first 2018 --last 2024`. As actually run, the script stopped at the first pytest failure and again at `games-eval` (which needs `pbp --long`, since added to the script); the tests were rerun in a fresh clone of `51baa10`, and `pbp --long` plus `games-eval` were then run by hand in that same clone. The script has therefore not been run end to end in one piece. Code for chunks 7 and 9 changed after the clone; it does not touch the core tests or `games-eval`.
- Tests: 84 passed, 10 skipped (the skips are tests that need artifacts the clean flow has not built, or the optional `ml` extra).
- The first attempt exposed one defect: `tests/integration/test_live_consistency.py::test_live_feature_frame_matches_training_table` failed on a brand-new data directory because it read the walk-forward table, which only `walkforward` creates. The test now skips when that table is absent (commit `51baa10`). The script also gained `pbp --long`, which `games-eval` needs.
- `games-eval` log loss against the Vegas closing line, 2018 to 2024 pooled (1,855 games), clean clone against `docs/results/games.md`: Elo +0.0287 (documented +0.0287), ridge football-only +0.0222 (+0.0222), LightGBM football-only +0.0206 (+0.0206), ridge with line +0.0083 (+0.0083), LightGBM with line +0.0052 (+0.0052). The documented table gives point differences only for the pooled period, so interval endpoints were not compared. The Vegas log loss on the pooled sample is 0.6092.
- Not reproduced in this pass: the research chunks that need the `ml` extra and long fits (component filters, play models, drive-sequence models), whose inputs are cached under the data directory and take hours; and the Kaggle runs. Each has a CLI command and a results file listed in `docs/results/`, and the `ml` extra was installed and run on the author's Windows machine only (chunk 1); it was not tested on a clean machine.
