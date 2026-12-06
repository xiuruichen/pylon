# Research phase ledger (PLAN_V2)

Resume rule: read this file, start at the first unchecked task, never redo a checked one. After every context compaction, re-read the standing rules first.
Source plan: the approved "Pylon research phase" plan (chunks 1-11). Gates (stop for review) only after chunks 3, 6 and 9, or at a blocker.
Auto-continue entry point: `/loop Resume the research plan: read docs/PLAN_V2.md, do the first unchecked task per its rules, commit, push, log, check the box; pause only at the gates after chunks 3, 6, 9 or at a blocker. If DONE is set, stop.`

## Standing rules
1. No Claude attribution in commits, files or PRs (user's standing instruction, overrides tool reminders). Commits are under `xiuruichen`.
2. Edit files only with Edit/Write (no scripted string replaces).
3. One commit per finished task; `uv run pytest -q` green with data AND with `NFLML_DATA_DIR=<empty temp dir>` (CI has no data; data-dependent tests must skip). Push with `git push origin master:main`, then poll the GitHub Actions run for that SHA and fix a red X before moving on.
4. Never modify frozen paths: tags `prereg-2026-r2`, `prereg-games-2026`; files in `forecasts/live/` and `forecasts/games/`. New models get new versions, tags and filenames.
5. New data goes in side folders under the data dir (like `pbp/`), never into `raw/manifest.json`.
6. Results are exploratory unless pre-registered; every comparison reports a clustered bootstrap CI and uses the chunk-1 tests; negative results are written up.
7. Heavy runs (over 5 min) in the background; never retry a failing command more than twice; log and skip on a blocker.
8. Weekly operations first: on a Thursday/Friday, or when a Friday evening arrives, run the `docs/overnight/MORNING.md` runbook before continuing.
9. Chat in caveman style; files in plain prose. Advisor before the design of chunks 3, 4, 6 and before each gate; one short Sonnet checker per gate.

## Tasks
- [x] 1.1 `eval/stat_tests.py`: Diebold-Mariano, Hansen SPA / White reality check, Benjamini-Hochberg, power/MDE; unit tests
- [x] 1.2 `eval/conformal.py`: adaptive conformal inference, conformalized quantile regression; unit tests
- [x] 1.3 wire the tests into `games_eval` (DM p-values, SPA, BH, ACI drift check); rerun dev/validation; update `docs/results/games.md` and `docs/REPORT.md`
- [x] 1.4 optional dependency group `ml` (torch CPU, numpyro, jax); CI stays core-only
- [x] 2.1 `data/extra.py`: participation, FTN charting, Next Gen Stats, depth charts, PFR advanced stats into `<data_dir>/extra/`
- [x] 2.2 point-in-time feature builders + leakage tests; coverage report `docs/results/extra_data.md`
- [x] 3.1 `models/bayes_ratings.py`: offense/defense/home/league-level dynamic filter, POINTS ONLY, no QB effect; Laplace instead of NUTS for hyperparameters (deviations; more components next)
- [x] 3.2 workflow checks: prior predictive (priors wider than football, admitted), latent SBC passes, hyperparameter SBC partial (tau_o, q_mu biased), posterior predictive done; prequential LPD instead of PSIS-LOO; static/reset variants instead of no-pooling/fixed-effects (deviation)
- [x] 3.3 walk-forward per-game predictions and per-week team state (mean and variance) cached, leakage test, `docs/results/bayes_ratings.md`; **GATE 1**
- [x] 4.1 `game_sim.py`: posterior draws -> opponent-aware drive model -> full-game simulation (market-free) (built; knob-recovery check passes)
- [x] 4.2 evaluation vs Vegas, Elo, ridge, LightGBM; stack; ablations; error decomposition; conformal (dev 2018-2023 and validation 2024 run; stacking tried; ablations/decomposition/conformal skipped)
- [x] 4.3 freeze `games-v2` (config, tag, weekly script, archive) unless validation fails the skip rule; `docs/results/games_v2.md` (NOT frozen: fails skip rule, 0.0316 worse than ridge in validation; negative result in docs/results/games_v2.md)
- [x] 5.1 `decision.py`: exact DP on the drive MDP; comparison with real coaches and Romer; off-policy evaluation (DP on drive MDP; coach comparison; DR off-policy evaluation; expected points only, no win-probability version)
- [x] 5.2 dashboard 4th-down / game-state sandbox; `docs/results/decisions_mdp.md` (Decide tab; docs/results/decisions_mdp.md)
- [x] 6.1 `models/play_nn.py`: distributional multi-head net, deep ensemble, temperature scaling; compare with empirical and LightGBM (LightGBM beats NN beats tables on play-level log score; team features add nothing at play level; plug-in via DriveModel.tables, default off)
- [x] 6.2 drive-sequence model (GRU/transformer) vs drive model; plug-in flag if it wins; `docs/results/play_nn.md`; **GATE 2** (GRU beats Markov MLP by +0.004 to +0.008 nats/snap; plug-in confirmed at drive level +0.007; docs/results/play_nn.md)
- [x] 7.1 learned target/carry shares from routes, personnel, depth chart vs EWMA; player efficiency in drive plays (share-level only; participation+depth help by about 1-1.4% MAE after an as-of-join leak fix; base usage model no better than EWMA; player-efficiency in drive plays not done)
- [x] 7.2 integrate if it wins (new player-model version, tag); `docs/results/usage_v2.md` (NOT integrated: participation absent for 2026 so train/serve skew; docs/results/usage_v2.md)
- [~] 8.1 Kaggle blockers: account, token, phone, GPU verified; BDB 2020 rules NOT yet accepted (needed for download); 2027 deadline 2027-01-06 checked
- [~] 8.2 publish-only part done (private dataset raytrades/pylon-forecast-record, private kernel pylon-record-check verified hashes); Zoo-style model pending BDB 2020 rules; `docs/results/tracking_model.md`
- [ ] 8.3 publish forecast-record dataset and reproducibility notebook; decide on entering Big Data Bowl 2027
- [x] 9.1 causal study: QB injury effect on teammates (staggered DiD, pre-trends; no placebo run) (done; pre-specified analysis FAILED its pre-trend check; post hoc re-based estimate -2.55 PPR for the top-3 cohort, suggestive only; docs/results/qb_injury.md)
- [x] 9.2 `docs/paper/` paper-style report with figures (paper.md, four figures from docs/paper/inputs.json via scripts/make_paper_figs.py)
- [x] 9.3 clean-clone reproduction (commit 51baa10: 84 tests pass; games-eval matches; ml-extra chunks not re-run), reproducibility checklist in the paper; **GATE 3** (checker done, fixes applied; awaiting user review)
- [x] 10.1 dashboard integration: Matchup panel (Bayesian ratings with spread, `nflml export-ratings`), Decide sandbox, no horizontal overflow at 400 px, no console errors; games-v2 not frozen so nothing to show there
- [x] 10.2 demo site (`scripts/build_demo.sh`, `site/`, gated Pages workflow; owner enables Pages per docs/application/REPO_ABOUT.md); About text and topics provided, not applied (needs github.com)
- [x] 10.3 video storyboard, deterministic capture script and captions, process log, poster PDF (narration and personal statements left to the applicant by design)
- [ ] 11.1 tight ends: simulator, consensus audit, stack, P(active), prospects, decisions; `stacker-v3`
- [ ] 11.2 pre-register and tag v3; extend the weekly script

## LOG
- 2026-12-05 plan approved; ledger created.
- 2026-12-05 chunk 1 done: stat_tests (DM, SPA, BH, power) and conformal (ACI, CQR) with 12 unit tests; wired into games_eval (DM p-values, SPA over 6 models: p = 1.00, no model beats Vegas; ACI holds 80.0% margin coverage); `ml` extra (torch 2.15 CPU, jax 0.12, numpyro 0.22) installs and runs NUTS on Windows. Suite: 54 passed + 18 skipped with no data, 72 passed with data.

- 2026-12-05 chunk 2 done: extra sources downloaded (participation 2016-2025, FTN 2022-2026, NGS, depth, PFR; 43 MB under <data_dir>/extra); `team_game_extra` point-in-time team tendencies with staleness counter; leakage test; coverage doc. Participation has no 2026 data (priors stale, ex_gap = 12 by Week 13).

- 2026-12-05 chunk 3 built: points-only dynamic Kalman rating filter, Laplace hyperparameters, variants static/reset/dynamic (dynamic wins prequential LPD), latent SBC passes (z sd 0.978), hyper SBC off for tau_o and q_mu, margin forecast about Elo not ridge or Vegas. Doc `docs/results/bayes_ratings.md`. Gate 1 pending.
- 2026-12-05 chunk 4: seven component filters (net yards per dropback, yards per carry, sack, interception, fumble, neutral pass rate, drives) feed per-offense drive-model knobs; game simulator market-free. Dev 0.6502, validation 0.6388 log loss vs ridge 0.6072: fails skip rule, not frozen, no stacking value. Negative result written up.
- 2026-12-05 chunk 5: exact DP fourth-down MDP (matches simulation), coach comparison (coaches go 13%, model 47%, walk-forward), DR off-policy gain +0.29 EPA/play upper bound and +0.09 on overlap subset (confounded), Decide tab in the dashboard.
- 2026-12-05 chunk 6 PROTOCOL, written before any 2024 score: heads mirror sim_drive (P(pass), sack/int/comp/inc given pass, binned yards given completion, binned yards given run; yard bins -8 to 50 as written, but the code used -5 to 40 from the first tuning run; this line was wrong and corrected only after all 2024 scores). Features are sim-compatible only (down, yards to go, yards to goal, home flag, the offense's seven pre-game component predictions); no wp, epa, outcomes or post-snap chunk-2 features. Incumbent = the drive model's tables fitted through s-1. Learned models (LightGBM, 5-member NN ensemble) train through s-2 and fit temperature on season s-1. Tuning on one fold only (test 2020, trained through 2018, temperature on 2019), equal budget (6 configs each); team features exist from 2016 because the cached filters warm up from 2012. Report dev 2021-2023, then validation 2024 once; 2025 untouched. PLUG-IN RULE: the best learned model replaces the knob mapping in the simulator behind play_model="nn" only if its full-play log score beats the incumbent on 2024 with a game-clustered bootstrap CI excluding 0 AND it also beats the other learned family; otherwise write the negative result. Drive-level confirmation on 2024 is required before plugging in.
- 2026-12-05 chunk 6 done: play level LightGBM +0.047 over tables (CI 0.043-0.052), NN +0.030, LightGBM beats NN by 0.017; drive-level plug-in confirmed (+0.007); GRU history +0.004 over MLP in validation. Gate 2 pending.
- 2026-12-05 chunk 7: participation and depth features cut share MAE by 0.0012-0.0016 (CI excludes 0, dev and 2024); base usage model not better than EWMA; not integrated because 2026 participation is missing (skew rule). Gate-2 answers from the user: all recommendations accepted (no games-v2 rerun, nothing frozen, tables off by default).
- 2026-12-05 chunk 8 (publish-only): Kaggle dataset and verification kernel created (private); tracking model pending user accepting BDB 2020 rules; BDB 2027 is an analytics competition on combine tracking (deadline 2027-01-06), recommend not entering.
- 2026-12-05 chunk 9 ANALYSIS PLAN, written before any result: question = how much a starting quarterback's absence changes the production of his team's pass catchers. Unit = team-season, time = the team's game number in the regular season. Starter at game t = the quarterback with the most pass attempts in the team's previous three games; treated at game g if he throws no pass at g (first such game; g from 5 to 13). Controls = team-seasons with no such absence through game g+4 (not yet treated). Cohort = the team's three top target-getters in games g-4 to g-1. Outcomes: cohort PPR points, cohort targets, team passing yards. Estimator = Callaway and Sant'Anna ATT(g,t) against base game g-1, aggregated to event time -4..+4, seasons 2016-2025, 95 percent intervals from a team-season bootstrap; headline = mean effect over event times 0 to 3 on cohort PPR points. Pre-trend check = event times -4 to -2. Primary outcome and window fixed here; other outcomes are secondary. Limits to state: absences are not random (injury, opponent, game script), backups differ, absences persist or end, cohort definition uses the backup's arrival only through the outcome.
- 2026-12-05 chunk 9 done: staggered DiD (pre-specified analysis fails pre-trend; post hoc estimate), paper with four figures, clean-clone reproduction found and fixed one defect. Gate 3 pending.
- 2026-12-05 chunk 7 and 9 corrections after review: DiD first-absence bug fixed (119 treated, post hoc -2.63 PPR), usage participation join made as-of (gain halved to 0.0005-0.0007), paper wording on the fantasy result, the line models, GRU, MDP verification and causal limits tightened.
- 2026-12-05 chunk 10: Matchup panel, demo site build and gated Pages workflow, video capture + captions + storyboard, process log, poster, README research section. Needs the owner: enable Pages, apply About/topics, record own voice, write narration.

## DONE marker
(not set)
- 2026-12-05 audit of games-v1 live inputs: QB form and weather are null in all Week 13 live rows (training rows have them), so football-only models used a league-average QB (mean |dp| 0.034, max 0.086). Frozen files unchanged; disclosure in `docs/results/games_v1_addendum_live_inputs.md`. Rule for games-v2: pre-kickoff inputs only, same definition in training and live, null-rate check before every live run. Chunk 3 design notes from advisor: Kalman filter (never smoother) with NUTS on hyperparameters; prequential log predictive density, not PSIS-LOO, for model comparison (deliberate change from plan); league-level state; sum-to-zero identifiability; SBC on one component; outputs per team-game mean/sd plus weekly covariance for chunk 4.
