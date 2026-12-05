# Morning hand-off

Written at the end of the overnight phase (2026-12-04 to 12-05, local). Everything below is committed; `git log --oneline` is the audit trail and `docs/overnight/LOG.md` has one line per task.

## What you have now
- **A forecasting engine that works end to end on live data**: `uv run nflml forecast --archive` simulates the next unplayed week, stacks it with calibrated consensus, applies a learned play probability and conformal bands, and writes the dashboard input. A hidden-data test proves the live path equals the training-table path (exact equality of every model input), and a replay harness ran the production path on 26 past weeks as if they were the future.
- **A prospective record already started**: Week 13 of 2026 was archived before kickoff for two model versions (v1 sha `ed601d21...`, v2 sha `6c0e6cc6...`), and `configs/preregistration_2026_w13_w18.json` (+ its addendum) freezes stacker-v2 for weeks 13-18.
- **A new, honest research finding**: combine athleticism adds nothing to rookie-year prediction beyond draft slot (`docs/results/prospects.md`).
- **Calibrated uncertainty**: stack + conformal bands cover 50.5 / 80.1 / 89.2 / 94.2% at nominal 50 / 80 / 90 / 95.
- **A front door you can show**: README (top-down, calibrated claims, honest limits), `docs/REPORT.md` with generated figures, a v2 dashboard (published artifact, same link as before), CI workflow, and `docs/application/FACTS.md` (third person, includes an accurate AI-assistance statement for you to adapt).

## Headline numbers (walk-forward, annual refit, deterministic reruns; details in docs/REPORT.md and docs/results/)
| claim | number |
|---|---|
| stack vs calibrated consensus, MAE, 2024-2026, n = 9,662 | 4.472 vs 4.734 (-0.262 [-0.288, -0.233]); Spearman 0.641 vs 0.638 |
| simulator vs consensus, locked pre-registered test 2022-2025 | -0.207 [-0.265, -0.148] (about half is a stale consensus curve; recalibrated: -0.120 [-0.170, -0.070]) |
| mock-live replay, 2024 / 2025 weeks 5-18 | stack beats consensus -0.243 [-0.289, -0.185] and -0.282 [-0.316, -0.255]; wins all 26 scored weeks |
| conformal bands (nominal 50 / 80 / 90 / 95) | 50.5 / 80.1 / 89.2 / 94.2% |
| P(active) AUC | 0.912 (appearance rate 0.776) |
| unconditional expected-points MAE | 3.448 vs 3.822 (-0.374 [-0.415, -0.332]) |
| athleticism beyond draft capital | no (RMSE +0.79 [-0.08, 1.67]; late picks +2.08 [0.68, 3.75]; unchanged after dropping 86 unmatched prospects) |
| start/sit accuracy, stack vs consensus | 0.7699 vs 0.7688 (CI includes zero); lineup win rate 0.504 vs 0.500 (CI includes zero): no edge demonstrated |

## What went wrong during the night (read these; all are fixed or disclosed)
1. **A `.gitignore` rule (`data/`) had hidden `src/nflml/data/` and `dashboard/data/` from git.** Six source files were never committed, so the frozen tag `prereg-2026` could not run on a fresh clone (the clean-clone check caught it). Repair: tag `prereg-2026-r1` = the original tag plus exactly those files; the rule is now `/data/`; a test fails if an ignored file hides in a tracked tree. The v1 forecast file was first committed in `90853f5` (before the games), not `aadc709` as an early README line claimed (corrected).
2. **Monte Carlo draws were not fully deterministic** (an unordered array fed `rng.choice`), so regenerated forecasts differed from archived ones by noise. Fixed (sorted array, bit-reproducibility test) in tag `prereg-2026-r2`. Consequence you can see: the four stacker designs are so tied that the pre-declared selection rule flipped from the linear design to the LightGBM design by 0.0004 MAE between builds; the pre-registered linear design (A) remains production, and the docs say so.
3. **Two train/serve skews in the live path** (injury override leaking into P(active); live consensus curve fit on different rows) were fixed before the freeze and are guarded by a test that asserts exact equality of every model input against the training table.
4. **The pre-registered procedure named the wrong day** for the consensus scrape (scrapes are Fridays). Corrected in the addendum: forecast Friday evening after the scrape, before Sunday kickoffs. Thursday games get no consensus and are outside the record by design.
5. **Independent checker findings** (stale numbers in docs, a missing pooled scorer, a replay stamp earlier than the information it used, stale file names): all addressed. The pooled scorer is `uv run nflml live-status`.
6. **The regeneration job was reported "killed for low memory" but its script had in fact run to completion**; the rebuilt table's manifest shows `git_sha: unknown` because git could not be spawned at that moment. Content is deterministic; `bash scripts/regen_all.sh` at a clean tree restamps everything (about 5 minutes).
7. **Skipped on purpose**: tight ends (touches every table and result; start it as a fresh phase), season-long projections, draft assistant.

## What YOU must do (the live holdout only exists if forecasts are archived before kickoff)
Week 13 (Sunday 2026-12-06) is already covered. For each later week:
1. **Friday evening after the new FantasyPros scrape**, before the first Sunday kickoff (never switch branches in your main folder; the script uses a throwaway worktree of the frozen tag):
   - `uv run nflml ingest`
   - (the 2026 walk-forward rebuild now runs INSIDE `weekly_forecast.sh`, with the frozen code; do not run it from master)
   - `bash scripts/weekly_forecast.sh --dry-run` first if you like (forecasts into a scratch folder, archives nothing; it prints the latest consensus scrape date, which should be that Friday), then `bash scripts/weekly_forecast.sh`: it builds the `prereg-2026-r2` worktree, forecasts the next unplayed week, archives it with its SHA-256 into `forecasts/live/`, verifies `SHA256SUMS`, and commits. The dry run was already tested on this machine.
   - Then, for the dashboard (not part of the pre-registered record): `uv run nflml drives` (about 7 minutes; simulates drives for the newest live forecast) and `uv run nflml build-dashboard`. The dashboard opens on the Bengals' game that week (`MY` in `dashboard/index.html`; change the team code there).
   - **Game-result forecasts** (win probability, margin, total; frozen at tag `prereg-games-2026`): `bash scripts/weekly_games.sh` (add `--no-refresh` to skip the 4-minute play-by-play refresh, `--dry-run` to test). Week 13 was archived on Sat 2026-12-05 (sha256 `1b4d0628...`).
2. **After the games**
   - Game forecasts: `uv run nflml score-games --season 2026 --week <w>` then `uv run nflml games-status` (pooled log loss and CRPS against Vegas); commit `forecasts/games/scores/`. (give nflverse a day): `uv run nflml ingest`, `uv run nflml score-week --season 2026 --week <w>` (earlier model: `--model stacker-v1`), then `uv run nflml live-status` for the pooled pre-registered comparison. Commit `forecasts/live/scores/`.
3. Week 14's Thursday game (Dec 10) is excluded by design; archive the Sunday slate on Friday Dec 11.
4. After week 18, run `live-status` and report the pooled result whatever it shows (the interval will be wide with six weeks).

## Decisions for you
- **Next phase**: my recommendation is tight ends (completes the standard lineup), then feeding the learned play probability into the simulator's roster draws (teammate effects when a star is out), then rookies/new players on rosters via prospect priors, then season-long projections and a draft assistant for August 2027.
- **Application writing**: `docs/application/FACTS.md` is facts only. The personal narrative, your role, and how to disclose AI assistance are yours to write; programs differ on disclosure.
- **Repo visibility**: nothing has been pushed anywhere. If you publish the repo, keep `forecasts/live/` intact (the archive is only credible if its history is untouched) and keep tags `prereg-2026`, `prereg-2026-r1`, `prereg-2026-r2`.
- **Memory**: the machine ran short of free memory during the night (several large apps open). The full regeneration needs a few GB free.

## Where to look
README.md, docs/REPORT.md, docs/LAB_NOTEBOOK.md (full chronology incl. superseded numbers), docs/results/*.md, configs/preregistration_2026_w13_w18.json + `.addendum.md`, forecasts/live/, scripts/regen_all.sh, the dashboard artifact (same URL as before), `docs/overnight/LOG.md`.
