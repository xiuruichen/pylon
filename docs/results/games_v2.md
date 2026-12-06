# Market-free generative game simulator (games-v2 candidate): negative result

Status: exploratory. Development 2018 to 2023, validation 2024 scored once. The locked 2025 season was not touched. No betting-market input is used anywhere.

## What was built

`src/nflml/game_sim.py` simulates a whole game from the drive model. For each game the two offenses' drive-model knobs come from seven independent point-in-time rating filters (the chunk 3 filter run on other components, see `src/nflml/backtest/components.py`): net yards per dropback, yards per carry, sack rate, interception rate, fumble rate, neutral-situation pass rate, and possessions per game. Each filter's prediction for "offense i against defense j, home or away" is already opponent-aware, and is mapped onto the drive simulator: yardage multipliers by linear inversion of the league simulator's response, rate multipliers on the sack, interception and fumble tables, a logit shift of the play-calling model, and the possession count. Possessions alternate, start spots depend on the previous drive's result, and non-offensive scoring is added at a league rate. The points filter is not used to tune anything, so scoring emerges from the components. A one-off script (not kept in the repository) checked that the knobs reproduce their targets (league-average and strong-offense settings); it landed within a few percent on every component; the strong-offense yards per dropback comes out about 2 percent high because lower sack rates also raise net yards.

Simplifications, all stated in the module: no clock management, independent component filters, rating uncertainty not propagated, league-average non-offensive scoring, overtime as a coin flip. Each game uses 500 simulations; the win probability is the normal approximation to the simulated margin.

## Results (win-probability log loss; lower is better)

| Model | Development 2018 to 2023 | Validation 2024 |
|---|---|---|
| Vegas closing line | 0.6129 | 0.5875 |
| ridge, free features | 0.6354 | 0.6072 |
| Elo | 0.6421 | 0.6128 |
| Bayesian points-only filter | 0.6404 | 0.6245 |
| generative game simulator | 0.6502 | 0.6388 |

Against Vegas the simulator is worse by 0.037 on development (bootstrap 95 percent CI 0.027 to 0.049) and by 0.051 in validation (CI 0.026 to 0.075). It is worse than ridge by 0.015 on development and by 0.0316 on validation. The pre-set skip rule (worse than ridge by more than 0.03 log loss on validation means document it and do not freeze) therefore applies.

Diagnostics on development games: the simulated margin has correlation 0.350 with the real margin, against 0.385 for the points filter and 0.384 for ridge. The regression slope of real margin on simulated margin is 1.17 (the simulator is slightly under-dispersed in its means). Simulated totals run 1.3 points under the real totals and have a correlation of 0.21 with them. The simulated margin spread (14.0) is close to the real one (13.4).

Stacking does not rescue it. Mixing the simulator's margin into the Elo, ridge or points-filter margin at weights 0.3 or 0.5 never improved log loss on development (for example ridge alone 0.6348, ridge with 30 percent simulator 0.6363, three-way average 0.6375).

## Reading

Passing team strength through seven play-level components does not add information beyond what points alone carry, and loses some, probably because components miss what points capture (red-zone efficiency, special teams, penalties, quarterback-specific effects, game script) and because independent filters ignore how a team's strengths combine. The simulator's value is therefore descriptive (it generates plausible drive-by-drive games with realistic score spread), not predictive.

## Decision

Not frozen: no `prereg-games-v2` tag, no weekly script, no archive. Games-v1 (frozen, Week 13 archived) remains the live record. The live games-v2 slot is left open; a better component set (quarterback effects, red-zone, special teams, correlated component state) or the neural play model of chunk 6 could revisit it, in which case the freeze would happen then.

## Not done

Error decomposition (blowouts, quarterback changes, weather), conformal intervals and the ablation of components one at a time were skipped because the model fails the skip rule; the stack check above shows no incremental value to decompose.

Reproduce with `uv run nflml bayes-components` (component filters) and the games harness with `game_sim_predictor(load_pbp())`.
