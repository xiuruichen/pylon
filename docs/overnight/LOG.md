# Overnight log

One line per finished task: time, result, anything skipped or failed.

- 2026-12-04 plan approved; baseline commit ab60f44 (tag mvp-v1 at ab60f44).
- T1 done (commit d74f92a code; table built in ~25 min, 48,367 rows, 2020-2026). NOTE: manifest says git_dirty=true because ingest/cli were being edited concurrently; REBUILD at a clean HEAD before T5 so the stacker v2 provenance is clean (cheap, resumable: `nflml walkforward --force`). Smoke finding: appearance-rate p_active averages 0.73 but rostered players' actual play rate is 0.61 (miscalibrated; T3 target).
- T2 done (commit 1af9305): prospect model. Athletic testing adds NO value beyond draft capital (M3-M1 RMSE +0.79 [-0.08, 1.67]; late picks +2.08 [0.68, 3.75]); capital explains ~38% of rookie-year variance. Additive ingest tables added (combine, draft_picks, players, player_stats_early). docs/results/prospects.md.
- T4 done (commit 57df1e5): QB bias root cause = starter's share of team passing (84% sim vs 95% real) + TD allocation without position propensity + omitted 2-pt. Simulator fixed; QB component bias -1.49 -> -0.90. Pre-fix walk-forward table backed up in predictions/old/. REBUILDING the table at clean HEAD 57df1e5 in background (T1 rebuild; `wf2.log`); T5 waits for it. Old frozen-2021 `ev_2022_2026.parquet` and old table are NOT the live forecast's training data any more once T5 lands.
- T3 done: P(active) model AUC 0.912 vs 0.776 appearance rate; Brier 0.116 vs 0.189; unconditional expected-points MAE 3.58 vs 4.00 (-0.418 [-0.463, -0.375]); ablation shows signal split across injury report, consensus rank and role features; leakage test on report dates. docs/results/p_active.md.
- T0 done (commit 90853f5): ledger, immutable archive of Week 13 forecast (sha256 ed601d21...), forecast refuses archived weeks / fails loudly without saved predictions, 25 tests green. .gitattributes keeps archived bytes unmodified.
