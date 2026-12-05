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

## 2b. The stacker designs are tied, and the pre-declared selection rule flipped
The pre-registration freezes design A (linear) as the one "chosen by the pre-declared rule". After the deterministic rebuild the four declared designs are within 0.003 MAE of each other and the rule's pick
is the LightGBM design C, by 0.0004 (mean 2024-2025 MAE: A 4.4428, C 4.4424). The designs are statistically indistinguishable; design **A stays frozen as the production design**, and nothing else about the
freeze changes (details in `docs/results/stacker_v2.md`).

## 3. The weekly procedure named the wrong day for the consensus scrape
Step 1 of the pre-registered procedure says to forecast "Wednesday or Thursday (after the weekly consensus scrape)". Every FantasyPros scrape in the archive is dated a **Friday**, and the consensus join
only accepts a scrape at most four days before gameday, so a Wednesday or Thursday run for Sunday games would find only the previous Friday's scrape (about eight days old), produce no consensus, and fall back to the
no-consensus model, which is not the configuration that was validated. Corrected procedure: forecast on **Friday evening after the new scrape (or Saturday) and before the first Sunday kickoff**; verify the latest `ff_rankings`
scrape date is that Friday. Consequence by design: Thursday-night games (which kick off before the Friday scrape exists) get no consensus and are outside the record. Week 13 was archived on a Friday night and is unaffected.
Also: pooled scoring over weeks 13-18 is `uv run nflml live-status` (persists per-week player rows and computes the pre-registered week-clustered bootstrap); this scoring tool was added after the freeze and does not feed any forecast.

## What is frozen for weeks 14-18 (and what is not)
Use tag **`prereg-2026-r2`** (the commit that adds the sort and the tests above and otherwise differs from `prereg-2026-r1` only in evaluation/replay/dashboard/scoring tooling and documentation, none of which feed
a forecast; `docs/results/reproducibility.md` lists the diff of `src/` between r1 and r2). Model, features, designs, hyperparameters and the weekly procedure in the pre-registration are unchanged.
The Week 13 v2 forecast already archived is the record for Week 13 and was produced by the r1 code state (nondeterministic draw order).

## Addendum 2 (2026-12-05): walk-forward rebuild moved inside the frozen worktree
The runbook previously ran `nflml walkforward --seasons 2026 --force` from the main folder (master code). Any later simulator change would then have fed the frozen v2 forecast through an unfrozen table. `scripts/weekly_forecast.sh` now runs that step inside the `prereg-2026-r2` worktree. Experimental work (tight ends, model v3) uses a separate derived-data folder (NFLML_DATA_DIR plus NFLML_RAW_DIR_OVERRIDE for the shared raw tables) and never writes to the v2 data folder.
