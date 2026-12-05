# Bayesian dynamic team ratings (chunk 3)

Status: exploratory, development seasons 2018 to 2024 only. The locked 2025 season is not touched. No market input is used.

## Model

Each team-game gives two observations (home and away points). A linear-Gaussian state space holds a league scoring level mu, a home edge h, and an offense rating o_i and defense rating d_j per team. The mean for a team-game is mu + h*home + o_i + d_j, with noise sigma^2 divided by a weight. Ratings follow a weekly random walk (q_o, q_d; league level q_mu). At each new season ratings shrink by rho and gain extra spread tau. After every update the ratings are re-centred to sum to zero and the mean moves into mu. Only the Kalman filter is used, never a smoother, so each game's prediction uses results from earlier weeks only (proved by `tests/unit/test_bayes_ratings.py`: perturbing a game's result leaves all earlier and same-week predictions bit-identical).

Hyperparameters (sigma, q_o, q_d, tau_o, tau_d, rho, q_mu, h) are fitted by type-II MAP with a Laplace approximation (L-BFGS plus Hessian), refitted each season on earlier seasons only, and 200 hyperparameter draws are mixed into the predictive distribution. Each season's fit took roughly 15 to 25 seconds on this machine (observed, not logged). A NUTS fitter exists as a reference but was too slow for the walk-forward and has not been run on the real data.

Deliberate change from the plan: models are compared by prequential (one-step-ahead) log predictive density instead of PSIS-LOO. For a state-space model with sequential data the one-step-ahead density is exact and is the quantity that matters for forecasting. PSIS-LOO would be approximate and does not respect time order.

## Variants (prequential log predictive density of the home and away points, seasons 2018 to 2024, 1855 games)

| Variant | Mean log predictive density | Difference from dynamic (per game, week-clustered CI, test) |
|---|---|---|
| dynamic (weekly random walk, season carry-over) | -7.336 | reference |
| reset (ratings re-drawn each season, no carry-over) | -7.356 | dynamic better by 0.020, week-clustered 95% CI [0.012, 0.029], Diebold-Mariano p = 3e-5 |
| static (fixed ratings within season) | -7.426 | dynamic better by 0.090, week-clustered 95% CI [0.070, 0.109], Diebold-Mariano p = 2e-14 |

The dynamic variant wins both comparisons (123 weeks, 1855 games). The CI resamples whole weeks because games in a week share filter state; the test is applied to week-level mean differences in time order. Exploratory, not pre-registered. Static and reset stand in for the plan's fixed-effects and no-pooling comparisons: they are not those models, and a true no-pooling or fixed-effects fit was not run. Reproduce with `uv run nflml bayes-eval` (writes `docs/results/bayes_ratings.json`).

## Margin forecast against the game-model baselines (2018 to 2024, log loss on home win)

| Model | Log loss |
|---|---|
| Vegas closing line | 0.6092 |
| ridge (free features) | 0.6313 (worse than Vegas by 0.022, bootstrap CI [0.013, 0.031]) |
| Elo | 0.6378 (worse than Vegas by 0.029, CI [0.019, 0.039]) |
| Bayesian dynamic, points only | 0.6381 (worse than Vegas by 0.029, CI [0.020, 0.038]) |

The points-only filter is about equal to Elo and behind ridge and Vegas (Diebold-Mariano against Vegas p near 0; Hansen SPA does not reject that no model beats the benchmark, p = 1.0). Calibration is good: the standardized margin errors have sd 0.971. This is an honest single-component result: points alone carry no more information than Elo does. More observed components (EPA by pass and run, sacks, turnovers, play counts, with observation variance scaled by plays) are the next step, and the opponent-aware simulation in chunk 4 is where the posterior is meant to pay off.

## Workflow checks (`src/nflml/models/bayes_checks.py`)

- Latent-state calibration on simulated leagues drawn from the model itself (20 leagues, 13,120 standardized one-step state errors): mean 0.003, sd 0.978, 90 percent interval coverage 0.904, 50 percent coverage 0.517. The filter is correct.
- Hyperparameter simulation-based calibration (30 simulated leagues, truth drawn from the priors, 12 teams, 6 seasons): mean rank in the Laplace draws is near 0.5 for sigma (0.53), tau_d (0.51), rho (0.48), h (0.46), q_o (0.42), q_d (0.39). Uniformity is rejected for tau_o (mean rank 0.40, KS p = 0.009) and q_mu (mean rank 0.29, KS p = 0.001): the Laplace draws sit above the truth for these two weakly identified scales. Interpretation: with six seasons of simulated data the likelihood says little about them and the MAP-plus-Laplace approximation is biased upward there. The effect on forecasts was not measured in simulation; on real data the predictive calibration below is good, which suggests it is small. A NUTS reference would show it and is queued as optional. Hyperparameter calibration therefore only partly passes.
- Posterior predictive check on 2018 to 2024 real games (1855): home points z sd 0.994, away points 0.975, margin 0.971; 90 percent coverage 0.901, 0.901, 0.898; 50 percent coverage 0.502, 0.520, 0.553 (the margin interval at 50 percent is slightly too wide). Games decided by more than 21 points: 14.2 percent actual, 15.2 percent predicted. The model puts 0.9 to 1.6 percent of mass below zero points, a Gaussian artefact.
- Prior predictive (60 draws, league-size schedule): points per team-game have median 23.0 and a 1 to 99 percent range of -29 to 72, with 8.2 percent negative values. The priors, especially sigma (half-normal with scale 15), are wider than football warrants. They are weakly informative on purpose; the fitted hyperparameters (sigma about 9 to 10 on points) lie well inside them.

Fitted hyperparameters of the dynamic variant (posterior means of the Laplace draws, cached in `runs/bayes_pts/hyper_<season>.json`) are stable across seasons 2018 to 2024: sigma 8.95 to 9.02, home edge 2.46 falling to about 1.9 from 2021, rho 0.54 to 0.56 (about 45 percent of rating deviation is lost between seasons, which is large and indicates strong regression to the mean), q_o about 0.6, q_d about 0.47 points per week, tau_o 2.4 to 2.8. The static and reset variants fit sigma 9.7 and 9.0 and rho about 0.78.

## Limits

- One observed component (points). Not yet competitive with ridge or the market.
- Laplace instead of full NUTS for hyperparameters; two scales are biased in simulation.
- Development seasons only; nothing here is pre-registered.
