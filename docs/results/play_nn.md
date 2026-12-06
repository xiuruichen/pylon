# Learned play models and drive-sequence models (chunk 6)

Status: exploratory. Protocol fixed in `docs/PLAN_V2.md` before any 2024 score. Development seasons 2021 to 2023, validation 2024 touched by four separate pre-planned analyses (play level, drive-sequence, plug-in confirmation, and the chunk 4 game simulator), each run once with no model changes after seeing its 2024 result; 2025 untouched. The play-level protocol line in the ledger says yard bins of -8 to 50, but the code used -5 to 40 from the very first tuning run; the ledger line was wrong and was corrected only after all 2024 scores were in, so the written protocol and the run disagreed. The first plug-in check also crashed on an out-of-range field-position index (a yards-to-goal above 99 after a sack) and was re-run once after the bounds fix, before any result was seen. Hyperparameters were tuned on one fold only (test 2020), with six configurations per model family.

## Setup

The play-outcome task mirrors the drive simulator's factorization: call (pass or run), outcome of a pass (sack, interception, completion, incompletion), yards of a completion and yards of a run, with yards clipped to -5 to 40 and classified so every model gives a full distribution. Features are those the simulator can use: down, yards to go, yards to goal, home flag, goal-to-go, and the offense's seven pre-game component predictions from chunk 4. Win probability, EPA, play outcomes and post-snap fields are excluded by an allowlist that a unit test checks. Three model families are compared: the drive model's own empirical tables (the incumbent, fitted through the season before the test season), LightGBM, and a five-member neural network ensemble (three hidden layers, four heads). Both learned models train through two seasons before the test season and fit a temperature on the season before it; every distribution gets the same small uniform floor. The scores are full-play log scores (sum of the head log probabilities of what happened), compared with a game-clustered bootstrap and a Diebold-Mariano test on week sums.

## Play level: LightGBM beats the network, both beat the tables

| Mean full-play log score (higher is better) | Dev 2021 to 2023 | Validation 2024 |
|---|---|---|
| empirical tables | -3.4882 | -3.5001 |
| neural ensemble, context only | -3.4624 | -3.4718 |
| neural ensemble, with team features | -3.4621 | -3.4698 |
| LightGBM, context only | -3.4430 | -3.4484 |
| LightGBM, with team features | -3.4476 | -3.4531 |

Differences on validation, game-clustered 95 percent CIs: LightGBM (with team features) minus tables +0.047 [0.043, 0.052]; neural ensemble minus tables +0.030 [0.027, 0.034]; LightGBM minus neural ensemble +0.017 [0.014, 0.020]. Development gives the same ordering (+0.041, +0.026, +0.0145). The gains over the tables sit almost entirely in the completion-yards head: the tables pool plays into seven distance classes and a red-zone flag, while the learned models use exact distance and field position. The ranked probability score of the yards heads improves only by about 1 percent, so the log-score gain is mostly about fine structure and tails, not the centre of the distribution.

Two further findings. First, tree models beat the network on this tabular task, as Grinsztajn et al. (2022) predict, by a margin the equal tuning budget did not close. Second, the team features add essentially nothing at play level: context-only LightGBM scores slightly better than the full version in both periods, and the network is unchanged on development and 0.002 worse without them on validation. Team strength shows up in how many points a team scores, but it moves single-play outcome distributions too little to detect here.

## Drive level: plug-in confirmed, modestly

Plug-in rule (written before scoring): the best learned model enters the simulator only if it beats the tables on 2024 with a CI excluding zero, beats the other learned family, and a drive-level check agrees. All three held, with two caveats. The model plugged in is the context-only LightGBM, chosen over the full-feature version on development (-3.4430 against -3.4476), not on 2024. Its own numbers, from the saved scored plays (no new 2024 scoring; computed by `paired(plays, a, b)` in `backtest/play_eval.py` on `runs/play_nn/plays_dev.parquet` and `plays_validation.parquet`): validation +0.052 over the tables [0.047, 0.056] and +0.021 over the full-feature network [0.018, 0.025]; development +0.045 [0.043, 0.048] and +0.019 [0.017, 0.021]. And the rule gave no numeric pass criterion for the drive-level check, so "agrees" was judged after seeing it; the drive-start interval (0.0004 to 0.0133) clears zero only barely. `src/nflml/models/play_tables.py` evaluates the context-only LightGBM (trained through two seasons earlier, temperature on the previous season) on a grid of states and the simulator reads it when `DriveModel.tables` is set; the default (None) leaves the simulator unchanged, which a test pins (points per drive from `drive_stats` reproduce to three decimals; `game_sim` and `decision` call the same simulator but are not separately tested). With the tables on, the passing-play `air` field is always zero because the learned tables do not model air yards. Long plays above the 40-yard bin are sampled from the training seasons' long plays so big plays are not truncated.

On held-out 2024 drives (2500 random snaps and 2500 drive starts, 400 simulated drives per state): drive-result log score improves by +0.0081 per snap (95 percent CI 0.0014 to 0.0154) and +0.0069 at drive starts (0.0004 to 0.0133). Points per drive from drive starts: actual 2.161, tables-based simulator 2.052, empirical simulator 1.989. The simulator still under-scores, as noted in chunk 4, but less so. The gain is real and small. It has not been propagated to games-v2 (not frozen) or to the dashboard drive view, and the dashboard drive simulation still runs on the empirical tables.

## Does history matter? (GRU against Markov MLP)

At every snap of held-out drives, three predictors of the drive's final result were compared: the simulator started from the current state, an MLP on the current state plus the team features, and a GRU on the full play history so far plus the same state features (three seeds each, one fixed configuration, no tuning for either; end-of-half drives and safeties excluded).

| Comparison (log score per snap) | Dev 2021 to 2023 | Validation 2024 |
|---|---|---|
| GRU minus MLP, all snaps | +0.0082 [0.0063, 0.0104] | +0.0041 [0.0009, 0.0071] |
| MLP minus simulator, subsample | +0.033 [0.026, 0.041] | +0.033 [0.019, 0.047] |
| GRU minus simulator, subsample | +0.040 [0.032, 0.048] | +0.031 [0.015, 0.047] |

Drive history carries a little information beyond the current state: the GRU beats the Markov MLP on all snaps in both periods. On the 2500-snap subsample used for the simulator comparison the 2024 gain disappears (-0.0018, CI -0.0075 to 0.0041), so the validation evidence is the all-snaps number, small and half the size of development. The GRU's advantage is concentrated after the first few plays and nil at drive start (no history exists there), as expected. Learned models beat the simulator by 0.03 to 0.04 nats per snap in both periods; that gap mixes learning, team features and the drive model's lack of calibration to its own 4th-down and clock behaviour.

## Limits

- Context-level features only; no score, clock, formation, personnel or defensive information was used, because the simulator cannot use them and new ingest was out of scope. A richer play model could do more, but it could not be plugged into the current simulator.
- Tuning used a single fold and six configurations per family; the network may have more to give with a longer search, but the gap to LightGBM is large relative to the differences between its own configurations (0.003 to 0.008 in full-play log score on the tuning fold). Tuning used two ensemble members per configuration; evaluation used five.
- The drive-level check uses Monte Carlo samples and a subsample of snaps.
