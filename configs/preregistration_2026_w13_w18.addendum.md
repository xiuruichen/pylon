# Addendum to the 2026 weeks 13-18 pre-registration (written 2026-12-05, before any Week 13 result)

The pre-registration (`preregistration_2026_w13_w18.json`, committed `084713e`) freezes the model at git tag `prereg-2026` (commit `e5fa288`). Verification on a clean clone found two
defects in that freeze. Neither changes the model's statistics, but both are disclosed here because a pre-registration should say exactly what was frozen.

## 1. The frozen tag was not runnable on its own
A `.gitignore` rule `data/` (meant for a top-level data folder) also ignored `src/nflml/data/` (ingest, scoring, schemas, prospect table, ECR audit) and `dashboard/data/`.
Those six source files were therefore never committed, and a fresh clone of `prereg-2026` fails with `No module named 'nflml.data'`. The files were on disk and
unchanged when the archived forecasts were generated (every file was last modified before the tag commit at 22:43:10 local, and the forecast stamps record a clean tracked tree).
Repair: tag **`prereg-2026-r1`** = `prereg-2026` plus exactly those six files, nothing else (commit `dc926c2`). The original tag is left untouched. The ignore rule was fixed to `/data/`
and a test now fails if any ignored file hides inside `src/`, `tests/`, `configs/`, `docs/`, `forecasts/` or `dashboard/`.

## 2. The Monte Carlo draws were not fully deterministic
The empirical primary-QB share array was built from an unordered `group_by`, and `rng.choice` depends on array order, so two runs of identical code gave different simulated means
(single players differ by up to a few points at 200 simulations; pooled errors are unaffected). Consequences: the archived forecasts cannot be regenerated bit for bit, only up to Monte Carlo
noise (regenerating the v2 Week 13 forecast moved individual stack values by up to 0.55 points and 90% bounds by up to 4.7 points, while `p_active` and consensus inputs were identical);
and the headline numbers in the documents are one Monte Carlo draw of the evaluation, reproducible to within a few thousandths of MAE (see `docs/results/reproducibility.md`).
The archive files and their SHA-256 values are the record. Repair: the array is sorted, and a test asserts bit-identical repeated simulations. This is a draw-order change only, not a model change.

## What is frozen for weeks 14-18 (and what is not)
Use tag **`prereg-2026-r2`** (the commit that adds the sort and the tests above and otherwise differs from `prereg-2026-r1` only in evaluation/replay/dashboard/scoring tooling and documentation, none of which feed
a forecast; `docs/results/reproducibility.md` lists the diff of `src/` between r1 and r2). Model, features, designs, hyperparameters and the weekly procedure in the pre-registration are unchanged.
The Week 13 v2 forecast already archived is the record for Week 13 and was produced by the r1 code state (nondeterministic draw order).
