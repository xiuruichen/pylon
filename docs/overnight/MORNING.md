# Morning hand-off

Written during the overnight phase (2026-12-04 to 12-05, local). Everything below is committed; `git log --oneline` is the audit trail and `docs/overnight/LOG.md` has one line per task.

## What you have now
- **A forecasting engine that works end to end on live data**: `uv run nflml forecast --archive` simulates the next unplayed week, stacks it with calibrated consensus, applies a learned play probability and conformal bands, and writes the dashboard input. A hidden-data test proves the live path equals the backtest path (exact equality of every model input), and a replay harness runs the production path on dozens of past weeks as if they were the future.
- **A prospective record already started**: Week 13 of 2026 was archived before kickoff for two model versions (v1 sha `ed601d21...`, v2 sha `6c0e6cc6...`), and `configs/preregistration_2026_w13_w18.json` freezes stacker-v2 (git tag `prereg-2026`) for weeks 13-18.
- **A new, honest research finding**: combine athleticism adds nothing to rookie-year prediction beyond draft slot (`docs/results/prospects.md`).
- **Calibrated uncertainty**: stack + conformal bands cover 50.3 / 80.0 / 89.1 / 94.2% at nominal 50 / 80 / 90 / 95.
- **A front door you can show**: README (top-down, calibrated claims, honest limits), `docs/REPORT.md` with generated figures, a v2 dashboard (published artifact, same link as before), CI workflow, and `docs/application/FACTS.md` (third person, includes an accurate AI-assistance statement for you to adapt).

## Headline numbers (walk-forward, annual refit; details in docs/REPORT.md)
| claim | number |
|---|---|
| stack vs calibrated consensus, MAE, 2024-2026, n = 9,662 | 4.473 vs 4.734 (-0.262 [-0.288, -0.234]); Spearman 0.640 vs 0.638 |
| simulator vs consensus, locked pre-registered test 2022-2025 | -0.207 [-0.265, -0.148] (about half is a stale consensus curve; recalibrated: -0.120 [-0.170, -0.070]) |
| conformal bands (nominal 50 / 80 / 90 / 95) | 50.3 / 80.0 / 89.1 / 94.2% |
| P(active) AUC | 0.912 (appearance rate 0.776) |
| unconditional expected-points MAE | 3.448 vs 3.821 (-0.374 [-0.418, -0.332]) |
| athleticism beyond draft capital | no (RMSE +0.79 [-0.08, 1.67]; late picks +2.08 [0.68, 3.75]) |
| lineup win-rate edge | none demonstrated |

## Things that went wrong or were skipped (read these)
- **T1 table, first build was dirty**: it ran while files were being edited, so its manifest said `git_dirty: true`. It was rebuilt at clean commit `57df1e5` after the QB fix; active-eval and stacker-v2-eval were rerun at clean `e5fa288` and reproduce.
- **`prospects` and `qb-diag` result files** were produced at a dirty tree (before the final commits); their numbers are deterministic and were re-checked in the tests and docs but not re-stamped. Rerun both at a clean HEAD if you want clean stamps (`uv run nflml prospects`, `uv run nflml qb-diag`).
- **The advisor caught two train/serve skews** (injury override leaking into P(active); live consensus curve fit on different data); both fixed and covered by a test before pre-registering.
- **`/loop` was never started**, so no wakeups ran; the work ran in one interactive session. The sandbox clock showed the core tasks taking about an hour, so extra time went to the replay harness and the extras below.
- **Not done, on purpose**: tight ends (touches every table and result; do it as a fresh phase), season-long projections, draft assistant.

## What YOU must do (the live holdout needs it)
The pre-registered holdout (weeks 13-18) only exists if forecasts are archived before kickoff. Sunday 2026-12-06 games are already covered for Week 13. Then, each week:
1. **Wednesday or Thursday** (after the injury report and the weekly consensus scrape, before the first kickoff of the week):
   - `uv run nflml ingest`
   - `uv run nflml walkforward --seasons 2026 --force`
   - confirm a clean tree on the frozen code: `git status --short` must be empty and `git rev-parse prereg-2026` must be an ancestor of HEAD with no changes under `src/`
   - `uv run nflml forecast --archive`, then `git add forecasts dashboard/data && git commit -m "Archive 2026 week <w> forecast"` before kickoff.
2. **After the games** (give nflverse a day to update): `uv run nflml ingest`, `uv run nflml score-week --season 2026 --week <w>` (and for the earlier model, `--model stacker-v1`), commit `forecasts/live/scores/`.
3. Dec 7-10 matters most: Week 14 has a Thursday game (Dec 10); archive before it or that game is excluded from the record.
4. After week 18, run the pooled comparison described in the pre-registration and report it whatever it shows.

## Decisions for you
- **Next phase**: my recommendation is tight ends (completes the standard lineup), then feeding the learned play probability into the simulator's roster draws (teammate effects when a star is out), then rookies/new players on rosters via prospect priors, then season-long projections and a draft assistant for August 2027.
- **Application writing**: `docs/application/FACTS.md` is facts only. The personal narrative, your role, and how to disclose AI assistance are yours to write; programs differ on disclosure.
- **Repo visibility**: nothing has been pushed anywhere. If you publish the repo, keep `forecasts/live/` intact (the archive is only credible if its history is untouched) and consider pinning the `prereg-2026` tag.

## Where to look
README.md, docs/REPORT.md, docs/LAB_NOTEBOOK.md (full chronology incl. superseded numbers), docs/results/*.md, configs/preregistration*.json, forecasts/live/, the dashboard artifact (same URL as before), `docs/overnight/LOG.md`.
