# Starting-quarterback absence and his pass catchers: a staggered difference-in-differences (chunk 9)

Status: exploratory observational study; the analysis plan was fixed in `docs/PLAN_V2.md` before any result. Seasons 2016 to 2025, regular seasons. Reproduce with `uv run nflml qb-injury` (500 bootstrap draws, about 10 seconds; the result is deterministic, ties in the cohort are broken by player id); numbers are in `docs/results/qb_injury_did.json`. A review found that the first version of the code mislabelled the first absence for 21 units; it is corrected here and every number below is from the corrected run.

## Design

Unit: team-season; time: the team's game number. The starter before game t is the quarterback who threw the most passes in the team's previous three games. A team is treated at game g (5 to 13) if its starter throws no pass in game g and this is its first such game from game 4 on (a team whose first absence is game 4 falls outside every group and is neither treated nor a control). Controls for group g: team-seasons with no absence through game g+4. The cohort of pass catchers is the team's three top target-getters in games g-4 to g-1, with the same rule for control teams. Outcomes: cohort PPR points, cohort targets, team passing yards. Estimator: Callaway and Sant'Anna (2021) ATT(g,t) with the not-yet-treated comparison, no covariates and base game g-1, aggregated to event time with group-size weights; 95 percent intervals from a team-season bootstrap (500 draws). 320 team-seasons, 119 treated across nine groups (7 to 19 each).

## Result 1: the pre-specified analysis fails its own pre-trend check

With base game g-1, treated teams already look different before treatment. Averaged over event times -4 to -2, their cohort's PPR points are 3.13 higher than the controls' relative to the base game (95 percent CI 0.83 to 5.61) and their team passing yards 20.9 higher (CI 7.8 to 34.1); cohort targets show no clear pre-trend (-0.39, CI -1.37 to 0.62). The pre-specified post-treatment averages (event times 0 to 3) are therefore not interpretable: cohort PPR +0.58 (CI -1.72 to 3.06), cohort targets -1.01 (CI -1.99 to 0.12), team passing yards +9.0 (CI -2.8 to 21.9). They are reported because the plan said to, and they are contaminated by the base period.

## Result 2: a post hoc re-analysis

The treated teams' pass catchers are far below their earlier level in game g-1, the base game, which is what makes the pre-trend coefficients positive. One plausible reason is that some of these starters were already hurt, or left early, in game g-1; no file here checks this (for example the starter's attempts in g-1), so it is a conjecture. Re-basing on each unit's mean over event times -4 to -2 (a post hoc sensitivity analysis added after the check failed; not in the plan) shows the dip: at event time -1, cohort PPR is 3.13 points below that level and team passing yards 20.9 below. The three earlier event times are +0.36, +0.27 and -0.64 PPR, which average to zero only by construction and are not themselves proof of flat trends given intervals of about plus or minus 1.9.

With this base, the effects over event times 0 to 3 are:

| Outcome | Effect (95% CI) |
|---|---|
| Cohort PPR points per game (three top targets) | -2.55 (-4.45 to -0.66) |
| Cohort targets per game | -0.62 (-1.50 to 0.19) |
| Team passing yards per game | -11.9 (-24.0 to -0.3) |

Reading: when the starting quarterback is out, his team's three leading pass catchers score roughly two to three PPR points per game less together and the team passes for roughly 12 fewer yards. The change in targets is small and its interval includes zero. Event time 0 shows a team-yards drop of 25.6, the same size as the dip in game g-1, which fits the base-period problem more than a sudden effect of the absence.

## Limits

- Not causal. Absences are not random: the quarterback may be hurt because of the opponent or game flow, and the dip in game g-1 shows selection into treatment around the event.
- The post hoc estimate depends entirely on the base period. Swapping the base moves cohort PPR from +0.58 to -2.55, a swing of 3.1 points that is the g-1 dip. If the dip would have persisted without the absence (a starter playing hurt), the counterfactual lies below the pre-period mean and the post hoc estimate overstates the loss; if the dip was a one-game blip, it is about right. The data do not distinguish these.
- The post hoc intervals ignore the forking path (two base periods, three outcomes). Treat the sign and rough size as suggestive only; the pre-specified result is the failed analysis.
- Backups differ in quality, absences last different lengths (a returning starter still counts as treated), the three-player cohort is a design choice, and 119 treated team-seasons make single-group estimates noisy.
- No placebo-in-time or placebo-outcome test was run beyond the event-time pre-trends (the plan's task list mentioned placebos; they are not done).
- Only the first absence per team-season is used, with clean controls through g+4; later absences do not enter.
