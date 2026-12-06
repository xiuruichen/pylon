# Learned usage with participation and depth charts (chunk 7)

Status: exploratory, share-level only, retrospective. Not deployed. Development 2019 to 2023, validation 2024; 2025 untouched. Models train on seasons from 2016 up to the season before the test season; the configuration is fixed (no tuning), so there is nothing to select on the test seasons.

Reproduce with `uv run nflml usage-extra` (writes `runs/usage_extra_<time>.json` in the data directory).

## What was tested

The existing usage model (`src/nflml/models/usage.py`, a LightGBM on EWMA priors, schedule and rank features) predicts a rostered player's share of team targets and carries given that he plays. Five features were added (`src/nflml/backtest/usage_extra.py`): exponentially weighted shares of the team's offensive snaps, dropbacks and rushes the player was on the field for, over his earlier games (from participation data), his on-field share in his latest earlier game, and his depth-chart rank for the week. The participation state is joined as of the roster row's week from the player's latest strictly earlier game, and a unit test checks that a prior never sees the current or a later game and that a missing current-game row changes nothing. Participation priors exist for 99 percent of test rows and depth ranks for 95 percent.

A correction: the first version joined the prior to the current game's participation row, so a missing row (a player with no offensive snaps that week) showed up as a null feature, which carries information about the current game. A review found this; the as-of join fixes it, and the gains below are the corrected, roughly halved, ones.

## Results (mean absolute error of the share; lower is better)

| | EWMA prior | Base model | Base plus participation and depth | Extra minus base (95% CI, team-game clustered) |
|---|---|---|---|---|
| Targets, dev (18,102 player-games) | 0.0504 | 0.0502 | 0.0495 | -0.0007 [-0.0009, -0.0006] |
| Carries, dev (20,960) | 0.0517 | 0.0517 | 0.0512 | -0.0005 [-0.0008, -0.0003] |
| Targets, validation 2024 (3,731) | 0.0496 | 0.0499 | 0.0495 | -0.0005 [-0.0008, -0.0002] |
| Carries, validation 2024 (4,329) | 0.0502 | 0.0508 | 0.0502 | -0.0006 [-0.0010, -0.0002] |

Within-team rank correlation of predicted and actual shares: targets 0.707 to 0.714 (dev) and 0.743 to 0.749 (validation); carries 0.826 to 0.825 (dev) and 0.839 to 0.839 (validation), so there is no ranking gain for carries.

Two findings. First, the new features help a little, by about 1 to 1.4 percent of the error, with intervals that exclude zero in all four comparisons; the effect is small and the rank-correlation gain exists only for targets. Second, the existing learned usage model is no better than the plain EWMA prior: base minus prior is within noise in dev and slightly worse in validation (+0.0003 and +0.0006, intervals include zero).

## Why it is not integrated

Participation data is not published for 2026, so the participation features are null for every live row this season. A model trained with them and served without them would be exactly the train/serve skew this project documented in the games-v1 addendum. Depth ranks cannot be called servable from this work either: the file's publication timing was assumed to be before kickoff and not checked (its timestamp column is empty), and the depth-chart rows for 2025 and 2026 carry a different schema (null season) that `depth_table` currently drops. A depth-only variant therefore needs a schema fix and a timing check before it is tested. Integration (a new player-model version and tag) waits for 2026 participation data or for that variant; 2027 is the earliest clean live use.

## Not done

- Fantasy-point MAE and CRPS end to end (the plan's walk-forward 2020 to 2026): the usage model is one input to the layered simulator, and an end-to-end re-run was not attempted because the model cannot be served live anyway.
- Player-specific catch rate and yards per target inside simulated drive plays.
- A depth-only variant (see above).
- Tight ends (chunk 11).
