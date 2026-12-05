# Overnight ledger

Resume rule: read this file, start at the first unchecked task. Never redo a checked task. After every context compaction, re-read the standing rules first.

Started: 2026-12-04 (local). Baseline tag: `mvp-v1`. Hard wall-clock target: 8-9.5 h. T10 only if elapsed < 9 h.
If behind schedule drop in this order: T10, prospect view in T7, T4, then shrink T3 to a documented negative result. Never drop T0, T1, T2, T5, T8, T9. At the T5 boundary, if more than 5.5 h elapsed, cut remaining boxes by 15%.

## Standing rules
1. Never add Claude attribution to commits/PRs/files (no co-author trailers, no "generated with" footers). Commits are under the user's git identity.
2. Edit files only with Edit/Write. No python heredoc string-replace edits (they caused cp1252 corruption and a broken f-string). After any file write, check UTF-8 validity of tracked text files.
3. No confirmatory claims from 2022-2025 (spent) or 2021; label all such results exploratory. Never run `nflml final` again; never touch the locked runners except through their guards.
4. One commit per finished task; update README / docs in the same commit; run `uv run pytest -q` before every commit.
5. Do not re-ingest data (one data manifest all night); result files record git sha + data hashes.
6. A permission prompt or unrecoverable error: skip to the next task, log it, never retry a failing command more than twice.
7. Heavy runs (over 5 min) go in the background; do not poll; resume on notification.
8. Sonnet implements; one Sonnet checker at T8; advisor only at T1 (before heavy run), T5 boundary, T8.
9. Never overwrite anything in `forecasts/live/` (immutable prospective record).

## Tasks
- [x] T0 Harness (0.4 h). Tag mvp-v1; ledger + log; archive Week 13 forecast with sha256; forecast refuses to overwrite an archived week, writes model-versioned names, labels `stack_source`, fails loudly without the saved-predictions parquet. Done: tests + guard tests.
- [x] T1 Foundation table (0.5 h write + ~2 h background compute). Walk-forward predictions with annual refit (train_end = s-1) for 2020-2026; save per-row sim mean/sd/quantiles, p_active, played flag (offense_snaps > 0), rows for rostered non-players. Output `predictions/ev_walkforward.parquet` + manifest. Skip: restrict to 2023-2026 if compute > 3 h.
- [x] T2 Prospect model (2.5 h). Combine + draft + age to rookie-year PPR/usage; walk-forward by draft class; baselines: position mean, draft capital only, preseason ECR; does athleticism add beyond draft capital (CIs). Comps arrays for the dashboard. Done: walk-forward table, bootstrap CIs, join unit test, README section. Skip: report coverage honestly if joins < 80%.
- [x] T3 P(active) model (1.5 h). Label offense_snaps > 0; pre-gameday injury/practice features; Brier and log-loss vs appearance-rate baseline; unconditional expected-points metric. Done: leakage test on report dates; calibration table. Skip: negative result if gain < noise.
- [x] T4 QB root cause (1 h hard box). Oracle comparison of simulated vs realized QB components on 2021; fix inside simulator if a clear cause exists. Skip: log findings.
- [x] T5 Stacker v2 + calibrated intervals (1.5 h). Designs declared here before running; selection by fixed rule (lowest mean MAE on the held-out middle seasons); conformal intervals by position and sim spread; coverage and CRPS vs raw sim band. Done: coverage near 50/80/95 on held-out seasons.
- [x] T6 Front door (1.5 h). README top-down; history to docs/LAB_NOTEBOOK.md; docs/REPORT.md with figures from `nflml figures`; CI workflow (lint + data-free unit tests); docs/application/FACTS.md (factual third person; the user writes any first-person text).
- [x] T7 Dashboard v2 (1 h). Calibrated band, track-record tab, how-it-works tab, prospect/comps view if T2 done, week selector; Playwright check at 1500 px and 400 px; republish artifact.
- [x] T8 Verify (0.8 h). Clean-clone reproducibility pass; one Sonnet checker over the night's diff; advisor call; fix real findings only.
- [x] T9 Pre-register and finish (0.4 h). `configs/preregistration_2026_w13_w18.json` (+ addendum; model frozen at tag prereg-2026, runnable as prereg-2026-r1, forecasts from prereg-2026-r2); `nflml score-week`, `nflml live-status`; MORNING.md.
- [x] T10 Live-season test harness (stretch, 1.5 h box). `nflml replay` (pseudo-live replay of past weeks with archive + score), `nflml live-status`, one replayed example week for the dashboard.

## T5 pre-declaration (written before any stacker-v2 result exists)
Table: rebuilt walk-forward table (annual refit, clean HEAD 57df1e5). Conditional point target: `ppr_actual` on rows with `played`. Designs, per position:
A = linear [sim, ecr_wf, ecr_rank, l0] (reproduces stacker v1); B = A + sim_sd; C = LightGBM on [sim, sim_sd, ecr_wf, ecr_rank, l0, vegas_naive, pos, implied_pts, team_spread]; D = B + vegas_naive. Linear designs use a no-consensus fallback model (same features minus ecr) for the ~30% of rows without a consensus rank.
Selection rule (fixed now): lowest mean MAE over held-out 2024 and 2025 (each season predicted from earlier seasons only); 2026 is confirmation. Unconditional product: chosen stacker x P(active) model (T3) vs stacker v1 x appearance rate vs oracle.
Calibrated intervals: pooled walk-forward residuals of earlier held-out seasons, by position and sim_sd tercile, quantiles at 2.5/10/25/75/90/97.5; evaluate coverage and pinball loss vs the raw simulator band on 2024-2026.

## DONE marker
DONE (2026-12-05): T0-T10 complete. Clean-clone reproduction passed at fb67ad5 (42 tests; documented numbers reproduced, see docs/results/reproducibility.md). Remaining work is the user's weekly runbook (docs/overnight/MORNING.md) and the next-phase decision.
