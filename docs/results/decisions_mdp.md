# Fourth-down decisions as a Markov decision process (chunk 5)

Status: exploratory model output, not advice and not pre-registered. Neutral game states only (win probability 0.2 to 0.8, first three quarters, no kneels, spikes or two-point tries), regular seasons 2018 to 2025, 15,340 real fourth-down decisions.

## Method

`src/nflml/decision.py` treats the fitted drive model as an MDP with state (down, yards to go, yards to the opponent end zone). Play outcomes come from the drive model's play-calling mix and its yardage pools, sack, interception and fumble rates; field goals use its make-probability curve; punts use the empirical field position of the opponent's next snap. The value of a state is the expected net points of the possession, counting the field position handed to the opponent, so a touchdown is worth 7 minus the value of a kickoff and a turnover costs the value of the opponent's new field position. On fourth down the offense takes the best of go, field goal and punt. The equations are solved exactly by value iteration (converged in 15 sweeps and about 15 seconds for the drive model fitted through 2023; capped at 40 sweeps in the walk-forward). The drive model is fitted through 2025 for the dashboard table.

Checks (`tests/unit/test_decision.py`, need data): the field-goal choice sits in one contiguous band and never beyond 62 yards to the goal; values fall as the ball moves away from the goal; and with the model forced to go for it on every fourth down and penalties switched off, the dynamic-programming value of three test states matches the mean of thousands of simulated drives within Monte Carlo error. That last test confirms the equations and the simulator agree; it does not validate either against real football.

## Against real coaches

Coaches went for it on 13.1 percent of these fourth downs; the model says go on 46.6 percent. They agree on 64.2 percent of plays. Every season is graded with a policy whose drive model was fitted on earlier seasons only (walk-forward), so no play informs the policy that judges it.

| Yards to go | Coach go rate | Model go rate | Plays |
|---|---|---|---|
| 1 | 64% | 100% | 1777 |
| 2 | 30% | 99% | 1163 |
| 3 | 18% | 95% | 1158 |
| 4 | 10% | 93% | 1162 |
| 5 | 6% | 70% | 1211 |
| 7 | 3% | 27% | 1092 |
| 10 | 1% | 1% | 971 |

Direction matches Romer (2006) and later work: coaches are too cautious on short fourth downs near midfield. The size does not: the model's go region at 3 to 4 yards is almost certainly too wide, because conversion odds come from a pool of all third and fourth down plays by distance, which ignores that the defense is in a different mode on fourth down, and the model has no penalties, clock or personnel. Treat the exact thresholds with suspicion. Where the model disagrees with the coach, it claims +0.48 expected points per play for itself (+0.17 over all plays, unchanged by the walk-forward protocol); this is the model grading itself and is not evidence.

## Off-policy evaluation

A doubly robust estimate (Jiang and Li 2016) of the value, in nflverse EPA, of following the model's choice, with behaviour probabilities and per-action EPA estimated in bins of distance class and 10-yard field-position bucket and cross-fitted by season: coaches realize -0.071 EPA per play; following the model is estimated at +0.216, a gain of +0.286 per play (game-clustered bootstrap 95 percent CI 0.218 to 0.355, effective sample size 3259). Restricted to plays where coaches chose the model's action at least 10 percent of the time in that bin (78 percent of plays), the gain is +0.088. (The dashboard table itself uses a drive model fitted through 2025; the evaluation above does not.)

Read the first number as an upper bound and the second as the better estimate. The adjustment covers field position and distance only. Coaches choose when to go using things the data does not contain (score, time, weather, who is on the field, how the defense has played), and a doubly robust estimator cannot remove that bias. A gain of 0.29 EPA per play over about 1,900 decisions a year would be worth far more than any published estimate, which is a reason for doubt.

## Dashboard

The Decide tab shows, for any yards to go (1 to 20) and field position, the expected points of go, field goal and punt, the model's choice, and the values across the field. It carries a "model output, not advice" note. Table built by `uv run nflml decisions` into `dashboard/data/decisions.json`; checked in Playwright at 1500 and 400 pixels with no console errors.

## Not done

Win-probability version of the value function (the table is expected points only, which is a poor guide late in games or when far ahead or behind), a fourth-down conversion model that is specific to fourth downs, and any use of the player-level model.
