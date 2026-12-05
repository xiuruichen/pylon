# QB bias root cause (T4)

Command: `uv run nflml qb-diag` (season 2021, simulator fit through 2020, QBs who threw at least 10 passes, n = 529 QB-games). Exploratory.

Symptom: the simulator under-predicted QB fantasy points by about 1.4 points per game in the walk-forward backtest, and the stacker was papering over it.

**Team level is fine.** Attempts 35.0 sim vs 34.4 real, completion rate 0.650 vs 0.648, passing TDs 1.57 vs 1.54, rushing yards 114.5 vs 115.2; team passing yards were slightly *high* (255.9 vs 244.1). So the shortfall was not volume or yield.

**Cause 1, the starter's share of team passing.** QB passing yards and TDs are derived from receivers and then split among *active* QBs by prior attempt share. With a backup also drawn active (appearance rates are high for backups), the starter lost a random 10-20% share. In the 2021 diagnostic the primary QB held 84% of team passing yards in the simulator against 95% in reality. Fix: the highest-prior active QB is the primary passer and keeps a share drawn from the empirical distribution of primary-QB shares in training team-games (mostly about 100%); the remainder goes to the other active QBs by prior share.

**Cause 2, TD allocation by touches only.** Rushing and receiving TDs were allocated in proportion to carries and targets, which undercounts goal-line quarterback sneaks (0.112 simulated vs 0.166 real QB rushing TDs per game). Fix: weights are touches times a position-specific TD propensity fit on training data (also for the unlisted TE/FB bucket).

**Cause 3, omitted 2-point conversions** (about 0.2 pts per QB game; 0.06 per player). Fix: the mean 2-point fantasy points per player-game by position, fit on training data, is added as an expected value.

| QB component bias (sim minus real, 2021) | before | after |
|---|---|---|
| passing yards | -17.2 | -9.2 |
| passing TDs | -0.143 | -0.094 |
| rushing TDs | -0.053 | -0.032 |
| total QB points bias (components) | -1.49 | -0.90 (plus the 2-pt adder is now included) |

Caveat: conditioning on QBs who actually threw 10+ passes selects realized starters, so some remaining pass-yard gap is "who started" uncertainty rather than simulator error. The held-out effect on the walk-forward table is reported in the T1 rebuild section of `docs/overnight/LOG.md` and the results doc `docs/results/stacker_v2.md`.
