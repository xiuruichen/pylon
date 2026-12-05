# Game-result models vs Elo and the Vegas closing line

Walk-forward evaluation (`uv run nflml games-eval`): for each test season, every model is fit on played games of earlier seasons only; all features are point-in-time
(exponentially weighted over each team's previous games, carried across seasons; `tests/leakage/test_team_games.py` perturbs a game's own result and plays and checks that
its features, its Elo and its model predictions do not change). Splits: development 2018-2023, validation 2024, **locked 2025** (scored once at the pre-registered freeze).
Scoring: log loss and Brier (win probability), CRPS (margin and total as normal distributions, dispersion from training seasons only), game-level paired bootstrap (2,000 resamples).

Models: constant home edge; Elo with margin of victory (K, home edge and carryover chosen on seasons up to 2017); Vegas closing line (win probability from de-vigged moneylines,
margin = spread, total = total line); Model B, ridge or regularised LightGBM on play-by-play features (matchup differences of EPA per play, success rate, sack and turnover rates,
pace, points; quarterback form; rest, weather, division; Elo difference), **market-free**, and a **market-augmented** variant that also sees the Vegas line, total and implied probability.
Choices made on development seasons only: team-form half-life 6 games and ridge strength 1000 (a 5x5 grid; the spread across the grid was 0.635 to 0.644 log loss).

## Development, 2018-2023 (1,606 games; exploratory model selection)
| model | log loss | Brier | accuracy | margin CRPS | total CRPS | log loss vs Vegas (95% CI) |
|---|---|---|---|---|---|---|
| Vegas | 0.6129 | 0.2113 | 65.6% | 7.180 | 7.421 | reference |
| Elo | 0.6421 | 0.2241 | 62.7% | 7.430 | 7.902 | +0.0293 (+0.0192, +0.0394) |
| Model B ridge, market-free | 0.6354 | 0.2210 | 64.8% | 7.381 | 7.658 | +0.0226 (+0.0130, +0.0324) |
| Model B LightGBM, market-free | 0.6335 | 0.2202 | 64.2% | 7.387 | 7.677 | +0.0206 (+0.0101, +0.0305) |
| Model B ridge + market | 0.6221 | 0.2150 | 66.2% | 7.257 | 7.513 | +0.0092 (+0.0027, +0.0158) |
| Model B LightGBM + market | 0.6172 | 0.2131 | 64.9% | 7.243 | 7.533 | +0.0044 (-0.0023, +0.0109) |
| constant home edge | 0.6909 | 0.2478 | 53.9% | 8.011 | 7.902 | +0.0780 |

## Validation, 2024 (one season, 269 games; not used for any choice)
Vegas 0.5875; Elo 0.6128 (+0.0253, CI -0.0003 to +0.0516); ridge market-free 0.6072 (+0.0197, CI -0.0036 to +0.0421); LightGBM market-free 0.6084 (+0.0209);
ridge + market 0.5910 (+0.0035, CI -0.0103 to +0.0167); LightGBM + market 0.5974 (+0.0099). One season is noisy; the ordering matches development.

## What this says
- Football features add real signal over Elo (log loss 0.6354 vs 0.6421 in development) but do not catch the market: the best market-free model is about 0.02 log loss behind Vegas.
- Adding the Vegas line to the football features does not beat the line alone in either split (the intervals include zero or favour Vegas), which is what an efficient market predicts.
- Totals: Vegas has the best CRPS everywhere; the football models are 0.1 to 0.25 points behind.
- Honest framing for the live record: the goal is calibrated, measured predictions and a transparent comparison, not a claim to beat the market.
