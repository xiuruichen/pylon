# Starting-quarterback absence and his pass catchers: a staggered difference-in-differences (chunk 9)

Status: exploratory observational study, plan fixed in `docs/PLAN_V2.md` before any result. Seasons 2016 to 2025, regular seasons. Reproduce with `src/nflml/causal/qb_injury.py` (`analyze()`); numbers in `docs/results/qb_injury_did.json`.

## Design

Unit: team-season; time: the team's game number. A team is treated at game g (5 to 13) if the quarterback who threw the most passes in its previous three games throws none in game g (its first such game that season). Controls for group g: team-seasons with no such absence through game g+4. The cohort of pass catchers is the team's three top target-getters in games g-4 to g-1 (the same rule for control teams). Outcomes: cohort PPR points, cohort targets, team passing yards. The estimator is the Callaway and Sant'Anna (2021) ATT(g,t) with the not-yet-treated comparison, no covariates and base game g-1, aggregated to event time with group-size weights; 95 percent intervals are from a team-season bootstrap (500 draws). 320 team-seasons, 140 treated team-seasons across nine groups (8 to 31 each).

## Result 1: the pre-specified analysis fails its own pre-trend check

With base game g-1, treated teams already look different before treatment: averaged over event times -4 to -2, their cohort's PPR points are 3.13 higher than the controls' relative to the base game (95 percent CI 0.68 to 5.46), and their team passing yards 22.6 higher (CI 10.8 to 34.8). Cohort targets show no pre-trend (+0.07, CI -0.86 to 1.02). The pre-specified post-treatment averages (event times 0 to 3) are therefore not interpretable: cohort PPR +0.80 (CI -1.58 to 3.02), cohort targets -0.67 (CI -1.62 to 0.37), team passing yards +10.8 (CI -0.3 to 22.6). The point estimates above are what the plan said to report; they are contaminated by the base period.

## Result 2: why, and a post hoc re-analysis

The pre-trend gap is a dip in the base game itself. Teams whose starter misses game g tend to have lost him during, or been playing through injury in, game g-1, so their pass catchers' output in g-1 is depressed. Re-basing on each unit's mean over event times -4 to -2 (a post hoc sensitivity analysis added after the check failed; it was not in the plan) makes the dip visible: at event time -1, cohort PPR is 3.13 points below that level (and team passing yards 22.6 below), while event times -4 to -2 are flat by construction.

With this base, the effects over event times 0 to 3 are:

| Outcome | Effect (95% CI) |
|---|---|
| Cohort PPR points per game (three top targets) | -2.33 (-4.31 to -0.63) |
| Cohort targets per game | -0.73 (-1.60 to -0.05) |
| Team passing yards per game | -11.8 (-23.1 to -2.9) |

Reading: when the starting quarterback is out, his team's three leading pass catchers lose roughly two PPR points per game together (about one point per player), and the team passes for roughly 12 fewer yards. The effect is not instantaneous in yards (event time 0 shows -24, partly the same dip, and recovers toward zero by event time 4), and it is clearer in the cohort's points than in their targets.

## Limits

- Not causal in the strict sense. Absences are not random: the quarterback may be hurt because of the opponent or game flow, and the base-game dip shows selection into treatment around the event. The estimate with the post hoc base subtracts the dip, which assumes the dip would not have persisted without the absence.
- The post hoc base was chosen after seeing a failed pre-trend check, which is exactly the situation where researchers over-fit; the sign and size should be treated as suggestive. The plan's primary result is the failed analysis.
- Backups differ in quality, absences last different lengths (a returning starter counts as treated), the three-player cohort is a design choice, and 140 treated team-seasons make single-group estimates noisy.
- No placebo-in-time or placebo-outcome test was run beyond the event-time pre-trends (the plan's task list mentioned placebos; they are not done).
- Only the first absence per team-season is used, with clean controls through g+4; staggered later absences do not enter.
