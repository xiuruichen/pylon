# Learned usage with participation and depth charts (chunk 7)

Status: exploratory, share-level only, retrospective. Not deployed. Development 2019 to 2023, validation 2024; 2025 untouched. Models train on seasons from 2016 up to the season before the test season; the configuration is fixed (no tuning), so there is nothing to select on the test seasons.

## What was tested

The existing usage model (`src/nflml/models/usage.py`, a LightGBM on EWMA priors, schedule and rank features) predicts a rostered player's share of team targets and carries given that he plays. Five point-in-time features were added (`src/nflml/backtest/usage_extra.py`): exponentially weighted shares of the team's offensive snaps, dropbacks and rushes the player was on the field for over his earlier games (from participation data), his on-field share in his previous game, and his depth-chart rank for the week (published before kickoff). A unit test checks that a player's prior never sees the current or a later game. Participation priors exist for 96 percent of test rows and depth ranks for 95 percent.

## Results (mean absolute error of the share; lower is better)

| | EWMA prior | Base model | Base plus participation and depth | Extra minus base (95% CI, team-game clustered) |
|---|---|---|---|---|
| Targets, dev (18,102 player-games) | 0.0504 | 0.0502 | 0.0489 | -0.0013 [-0.0015, -0.0012] |
| Carries, dev (20,960) | 0.0517 | 0.0517 | 0.0504 | -0.0014 [-0.0016, -0.0011] |
| Targets, validation 2024 (3,731) | 0.0496 | 0.0499 | 0.0488 | -0.0012 [-0.0015, -0.0008] |
| Carries, validation 2024 (4,329) | 0.0502 | 0.0508 | 0.0491 | -0.0016 [-0.0022, -0.0011] |

Within-team rank correlation of predicted and actual shares rises from 0.707 to 0.717 (targets, dev) and from 0.743 to 0.754 (targets, validation); for carries 0.826 to 0.831 and 0.839 to 0.843.

Two findings. First, the new features help, by about 2.5 to 3 percent of the error, consistently across all four comparisons. Second, the existing learned usage model is no better than the plain EWMA prior: base minus prior is within noise in dev and slightly worse in validation (+0.0003 and +0.0006, CIs include zero). Most of the new model's gain over the prior is therefore the participation and depth information, not the learning.

## Why it is not integrated

Participation data is not published for 2026, so the participation features are null for every live row this season. A model trained with them and served without them would be exactly the train/serve skew this project documented in the games-v1 addendum. Depth charts do exist for 2026, but depth rank alone was not tested separately here. Integration (a new player-model version and tag) therefore waits for 2026 participation data, or for a depth-only variant to be tested. The 2027 season would be the earliest clean live use.

## Not done

- Fantasy-point MAE and CRPS end to end (the plan's walk-forward 2020 to 2026): the usage model is one input to the layered simulator, and an end-to-end re-run was not attempted because the model cannot be served live anyway.
- Player-specific catch rate and yards per target inside simulated drive plays.
- A depth-only variant, which would be servable now.
- Tight ends (chunk 11).
