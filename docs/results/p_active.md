# P(active): will a rostered player actually play? (T3)

Reproduce: `uv run nflml walkforward` (once), then `uv run nflml active-eval`. Numbers below are from the clean, deterministic run at commit `98d497a` (earlier runs at dirty trees differed in the third decimal).
Exploratory (2022-2026 seen before); walk-forward, test season s predicted only from seasons < s. n = 34,009 rostered QB/RB/WR player-games; 63.5% played (offense snaps > 0 or a stat line).

The simulator's old `p_active` was each player's appearance rate over the team's previous 6 games. It is miscalibrated: it averages 0.64 against a 0.635 play rate overall, but its deciles run
0.17 predicted vs 0.31 observed at the bottom and 1.00 vs 0.91 at the top.

| model | Brier | log-loss | AUC |
|---|---|---|---|
| appearance rate (old) | 0.189 | 0.713 | 0.776 |
| appearance rate, Platt-recalibrated | 0.183 | 0.541 | 0.774 |
| **LightGBM on pre-gameday features** | **0.116** | **0.364** | **0.912** |

Features: appearance rate, final injury-report status and practice participation, usage priors, recent form, position, spread/total context, and whether FantasyPros ranks the player.
Leakage guard: an injury report stamped on or after gameday is treated as unknown (`tests/leakage/test_active_reports.py`); in the data 17 rows (0.05%) were that late and were dropped.
Ablation (same walk-forward): without the injury report AUC 0.875; without consensus rank 0.874; without both 0.826. No single group explains the gain.

**Unconditional expected points** (P(play) x simulated points if he plays, scored against actual points with 0 when inactive; what start/sit decisions face): MAE 3.548 vs 3.960 for the
appearance-rate version (difference -0.412, 95% CI [-0.457, -0.367]); within-position-week Spearman 0.716 vs 0.627; an oracle that knows who plays reaches 2.926 / 0.846. Calibration by decile is close
to the diagonal (e.g. 0.68 predicted, 0.67 observed). In the stacker's evaluation (design A x this probability, `stacker_v2.md`) the same comparison gives 3.448 vs 3.822.

Limits: the final injury report is the last pre-gameday update, not the Sunday inactive list; "played" includes any snap; seasons 2020-2021 only provide training data for the earliest test year.

## p-active-v2 check: the `listed` defect (2026-12-06, exploratory)

The `listed` feature was built from `date_modified`, which is null for every 2025 and 2026 row (see `wire.md`), so it was false for all of those rows. The protocol was written in `docs/PLAN_V2.md` before the run. Variant B defines `listed` as "a report row exists for the player-week" in every season (the late-report guard is kept where a report date exists). Everything else is unchanged: same features, same LightGBM, walk-forward test seasons 2022-2026. Reproduce: `run_listed_compare()` in `backtest/active_eval.py`.

| rows | Brier A (date) | Brier B (row) | B minus A (95% CI, week-clustered bootstrap) | unconditional MAE A / B |
|---|---|---|---|---|
| 2022-2026 | 0.11586 | 0.11577 | -0.00010 [-0.00017, -0.00003] | 3.5484 / 3.5488 |
| 2025-2026 | 0.11425 | 0.11398 | -0.00027 [-0.00044, -0.00008] | 3.4519 / 3.4528 |

Reading: the declared rule is met (the interval excludes zero), but the effect is tiny and does not reach expected points (unconditional MAE is not better). The defect was real but nearly harmless, because the report status and practice codes already carry the information `listed` adds. B is adopted as `p-active-v2` for correctness (train and serve now use the same definition); it should not be described as an accuracy gain. The frozen model is unchanged.

A different problem shows in the 2025-2026 calibration table of B: at the low end the model over-predicts (predicted 0.09, observed 0.05; predicted 0.22, observed 0.14) and at the high end it under-predicts (predicted 0.985, observed 0.998). The model is under-confident in the recent seasons. That is a calibration drift, not a feature defect, and the next test is a recalibration step fitted on the previous season only.

## Chunk 1b: previous-season recalibration of P(active) (2026-12-06, exploratory, negative result under the declared rule)

Protocol in `docs/PLAN_V2.md`, written before the run; code `backtest/active_recal.py`. For test season s, a Platt map (one-feature logistic on the logit) or isotonic regression is fitted on the out-of-sample predictions for season s-1 only (model trained on seasons before s-1) and applied to season s. Test seasons 2023-2026, model = p-active-v2.

| rows | version | Brier | log loss | AUC | calibration error (10 bins) | unconditional MAE |
|---|---|---|---|---|---|---|
| 2024-2026 | raw | 0.11655 | 0.36495 | 0.9106 | 0.0223 | 3.5087 |
| 2024-2026 | Platt | 0.11718 | 0.36458 | 0.9093 | 0.0157 | 3.4947 |
| 2024-2026 | isotonic | 0.11761 | 0.36582 | 0.9083 | 0.0185 | 3.4939 |

Brier, Platt minus raw: +0.00063 (95% CI -0.00066 to +0.00223); isotonic minus raw: +0.00107 (-0.00030 to +0.00262). The rule required a Brier improvement with a CI excluding zero, so **no recalibration is adopted**. The maps reduce the calibration error and lower unconditional MAE a little (about 0.014 to 0.015 in 2024-2026), but these were not the declared criteria and were not given intervals, so they are a lead, not a finding. The under-confidence seen in 2025-2026 is therefore not removed by a one-season-lag correction; it may be sampling noise across only 1,238 rows per decile.

## Chunk 2: history features for P(active) (2026-12-06, exploratory; adopted as p-active-v3 under the declared rule)

Protocol in `docs/PLAN_V2.md`, written before any score; code `backtest/active_hist.py`, features in `models/active.py::add_history`. Four inputs built only from strictly earlier weeks: `report_streak` (directly preceding weeks on the injury report), `prev_report_code` (last designation within three weeks, 0 if none), `missed_last` (did not play his team's previous game in the table) and `missed_l4` (games missed of the last four). The design is p-active-v2 plus these four; same LightGBM; walk-forward test seasons 2022-2026. A unit test in `tests/leakage/test_active_reports.py` flips a row's own outcome and checks that its own features do not move.

| rows | version | Brier | log loss | AUC | unconditional MAE |
|---|---|---|---|---|---|
| 2024-2026 | v2 | 0.11655 | 0.36495 | 0.9106 | 3.5087 |
| 2024-2026 | v2 + history (v3) | 0.09905 | 0.31987 | 0.9325 | 3.4059 |
| 2022-2026 | v2 | 0.11577 | 0.36402 | 0.9119 | 3.5488 |
| 2022-2026 | v2 + history (v3) | 0.09943 | 0.32148 | 0.9319 | 3.4423 |

Brier, v3 minus v2: -0.0175 [-0.0226, -0.0122] (2024-2026) and -0.0163 [-0.0200, -0.0130] (2022-2026), week-clustered bootstrap. Unconditional MAE, v3 minus v2: -0.103 [-0.130, -0.077] and -0.106 [-0.130, -0.086]. Both parts of the rule are met. On the same 2024-2026 rows an oracle that knows who plays reaches 2.898, so v3 closes about 17% of the gap between v2 (3.509) and the oracle (0.103 of 0.608).

**Which input carries it** (v3 with one input removed, 2024-2026 Brier / unconditional MAE): without `missed_last` 0.1081 / 3.454; without `missed_l4` 0.1000 / 3.412; without `prev_report_code` 0.0995 / 3.407; without `report_streak` 0.0992 / 3.406; v3 itself 0.0991 / 3.406. Nearly all of the gain is whether he played his team's previous game. The history inputs alone (with position and week) reach Brier 0.1367, so they add to the rest and do not replace it.

**Correction made before this was adopted.** A first run of this chunk gave a smaller gain (Brier -0.0136) and was contaminated: the walk-forward table holds 1,975 player-weeks (about 4% of rows) twice, once for each of two teams (stale rosters after a trade; for example one row played, the other did not), and a shift over raw rows could read the same week's outcome. An advisor review prompted a check on the real table. History is now built on one row per player-week (played if he played for any team), and a week with no earlier game gives null instead of 0 (`tests/leakage/test_active_reports.py` covers the twin-row case). The corrected gain is larger, not smaller, partly because "no history" is now distinguishable from "never missed".

Limits: exploratory (2022-2026 were seen); `played` means any offensive snap or stat line; a prior-season last game counts as the previous game for week 1; a bye resets `report_streak`; `prev_report_code` looks back by week number. **Open finding:** the duplicate wrong-team rows also sit in the labels the older P(active) models train and score on; removing them with a rule that is available before kickoff (for example, keep the team on the latest roster) is the next test. Serving v3 needs a null-rate check on the live week's history features before any forecast is generated. The frozen forecast is unchanged; v3 appears only in the prospective v3 line.
