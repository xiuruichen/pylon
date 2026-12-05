# Addendum 1 to the games-v1 pre-registration: live inputs differ from training inputs

Dated 2026-12-05, before any 2026 game result was scored. The frozen config (`configs/preregistration_games_2026.json`), tag `prereg-games-2026` and the archive in `forecasts/games/` are unchanged.

## Finding
For the Week 13 forecast rows, nflverse's schedule does not yet carry the starting quarterback ids or the game-day weather. In every training row (played games) they are filled in. Audit of the 49 model input columns, live rows versus training rows (2014 onward):

| column | null rate in training | null rate in Week 13 live rows |
|---|---|---|
| `h_qb_epa_prior`, `a_qb_epa_prior` | 1.4% to 1.8% | 100% |
| `h_qb_n_prior`, `a_qb_n_prior` | 0.8% to 0.9% | 100% |
| `temp`, `wind` | 35.8% (mostly domes) | 100% |
| `indoors` | 0% | 15.4% |

The games-v1 models impute these, so the quarterback form feature acted as a league-average quarterback for every live game, and `qb_changed` was false. This is the same kind of training/serving skew found earlier in the P(active) model. The backtest numbers are not affected (every historical row had the real inputs), but the live record is scored on slightly different inputs than the backtest.

## Size of the effect
Estimated by re-predicting the 13 Week 13 games with quarterback form filled in from each named starter's own earlier games (an approximation of what a pre-kickoff input would be), same trained models:

| model | mean absolute change in home win probability | largest | mean absolute change in margin (points) | largest |
|---|---|---|---|---|
| ridge, football only | 0.034 | 0.086 | 1.26 | 3.3 |
| GBM, football only | 0.032 | 0.075 | 1.22 | 2.8 |
| ridge + line | 0.013 | 0.040 | 0.50 | 1.55 |
| GBM + line | 0.013 | 0.027 | 0.52 | 1.36 |

Largest single case: CIN at CLE, ridge (football only) home win probability 0.335 archived versus 0.249 with the real quarterbacks. The market-augmented models are much less affected because the line already prices the quarterbacks.

## Consequences
- The archived Week 13 forecasts stay as frozen and are scored as archived. Reports must say that the live inputs for the football-only models lacked quarterback form and weather.
- Rule for games-v2 and for any later live run: every input must be known before kickoff, built the same way in training and live. The quarterback input is the previous game's starter or the depth-chart quarterback for that week, from the same definition in both. Weather is imputed in both or used in neither.
- A pre-kickoff check will compare live and training null rates for every input column and stop the run on a mismatch.
