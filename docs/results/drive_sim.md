# Drive simulator: what it is and how well it matches real drives

The dashboard's **Field** tab replays one full simulated drive (down, distance, field position, who touches the ball) and shows the
outcome distribution of thousands of such drives. This note documents the model and its held-out validation. Code: `src/nflml/drive.py`;
data: nflverse play-by-play 2016-2026 in a slim table (`uv run nflml pbp`), kept outside `raw/` so the frozen forecast's manifest is untouched.

## Model (per offensive drive; no clock)
| piece | how it is estimated (seasons before the forecast season only) |
|---|---|
| start spot | empirical first-snap field position |
| play call | P(pass given down, distance class, field zone), shrunk to the down mean; logit-shifted to the game simulator's pass rate |
| 4th down | empirical go / field goal / punt policy by distance and field zone |
| pass | sack / interception / completion / incompletion by down group, distance class (1, 2, 3, 4-5, 6-7, 8-10, 11+) and red zone; (air yards, yards) pairs bootstrapped |
| run | yards bootstrapped by the same cells; fumbles lost at empirical rates |
| field goal | logistic make probability in distance (fitted coefficient is negative; a unit test enforces it) |
| penalties | accepted scrimmage penalties replay the down: empirical rates, yardage pools, share with an automatic first down |
| who touches the ball | the active set is drawn **once per drive** from each player's `p_active` (as in the game simulator); targets and carries are split among active players by their share, with a TE/other bucket |
| scoring level (per offense) | one multiplier on positive yardage, tuned so expected points per drive equal the game simulator's projected points after removing defensive and special-teams scoring. This is a **calibration target, not a validation**. |

Not modelled: clock and end-of-half drives, 2-point tries, safeties, defensive and special-teams scoring, punt distance, kick returns.

## Held-out validation (untuned model: multiplier 1, league pass rate)
Fit through season-1, compare with that season's real drives (end-of-half drives and safeties excluded). The real values carry a 95% interval from a
game-clustered bootstrap (400 resamples). Reproduce: `uv run nflml drive-eval --season 2025`.

| metric | 2023 sim / real | 2024 sim / real | 2025 sim / real |
|---|---|---|---|
| Touchdown | 21.7% / 21.9% | 21.7% / 24.5% | 21.7% / 25.0% |
| Field goal | 16.2% / 16.3% | 15.9% / 17.3% | 16.1% / 17.5% |
| Punt | 41.4% / 40.3% | 41.3% / 37.6% | 41.3% / 36.2% |
| Turnover (INT/fumble) | 12.3% / 12.6% | 12.4% / 11.7% | 12.2% / 11.6% |
| Turnover on downs | 5.7% / 6.2% | 6.0% / 5.7% | 6.1% / 6.8% |
| Points per drive | 2.00 / 2.02 | 2.00 / 2.23 | 2.00 / 2.27 |
| Scrimmage plays per drive | 6.09 / 5.91 | 6.09 / 6.01 | 6.10 / 6.05 |
| Yards per drive | 32.8 / 31.6 | 32.6 / 33.2 | 32.6 / 32.9 |

Third-down conversion by distance to go (1, 2, 3, 4-5, 6-7, 8-10, 11+ yards), simulated / real, 2025: 0.68/0.67, 0.57/0.57, 0.52/0.53, 0.46/0.45, 0.39/0.39, 0.30/0.31, 0.16/0.17.
The other two seasons agree within about 0.03 in every cell. Full tables with intervals are in `runs/drive_eval_<season>.json`.

## What the validation says
- **The play-level mechanics are right.** Plays per drive, yards per drive, turnover rates, third-down conversion in every distance class, and 2023 outcomes and points all match within the real data's sampling interval or very close to it.
- **The untuned model under-scores in 2024 and 2025** (touchdown rate 21.7% vs 24.5% and 25.0%, points per drive 2.00 vs 2.23 and 2.27, about 11% low), while yardage matches. Real drives convert the same yards into more touchdowns. Candidate causes, not separated here: the 2024 kickoff rules moved the average drive start about 2 yards closer to the goal (71.5 to 69.5 yards from the end zone), league scoring efficiency changed, and drive-to-drive variation in offense quality is not modelled.
- **A recent-seasons window does not fix it.** Fitting on the last 4, 3, 2 or 1 seasons left the 2024 and 2025 touchdown gap (21.3% to 22.5% vs 24.5 and 25.0%), so the full history is used.
- **Why this does not break the dashboard.** Each offense's scoring multiplier is tuned to the game simulator, which is anchored to Vegas lines, so the level bias is absorbed. Only the shape of drives (how many plays, how outcomes split) is inherited from the play-level model.
- **Known gaps** (see the not-modelled list) mean the replayed drive illustrates a plausible drive; it is not a prediction of Sunday's drives.

## Agreement with the game simulator (Week 13 2026, all 26 offenses)
Two quantities are tuned to the game simulator and one is not.
| quantity | how | agreement (drive model minus game simulator) |
|---|---|---|
| pass rate (dropbacks per scrimmage play) | logit shift of the play-calling model, found by bisection (the old fixed shift was only approximate) | mean -0.001, sd 0.004, max 0.008 (tuned) |
| points per drive | yardage multiplier by bisection, targets exclude defensive and special-teams scoring | mean +0.001, sd 0.050, max 0.088 points per drive (tuned) |
| plays per game | **not tuned**: drives per game is the league value, plays per drive comes from the model | mean +1.0, sd 1.6, max 4.3 plays: a genuine disagreement, shown on the dashboard |

The dashboard states for every visual whether it is model output, data or illustration: alignments, routes, defender rings, ball flight and punt distance are illustration only.
The opponent's defense enters only through the game simulator's projected points; the drive model has no opponent-specific parameters.

## Expected-points curve in the dashboard
For each of the 24 sampled drives per offense, every play's starting state (down, distance, spot) is simulated forward 500 times with the same tuned model; the mean points and
outcome odds are stored on that play (`ep`, `po`). The curve in the drive ribbon is that expected value before each snap, ending at the drive's actual points. These are
Monte Carlo estimates (about 0.1 points of noise at 500 runs) from the drive model, not from the game simulator, and they inherit the model's known under-scoring bias before calibration.

## Pipeline checks
- Unit tests (`tests/unit/test_drive.py`, synthetic play-by-play, no data directory): each drive has exactly one result and consistent points; outcome shares sum to 1; the ball never crosses the goal line without a touchdown; downs and distance reset on a first down and advance otherwise; same seed gives the same drives; field-goal probability falls with distance; the fit uses only seasons up to the cutoff; the tuned multiplier is monotone in the points target.
- Per-offense calibration residuals are in the table above (4,000 drives per offense, tuned on 6,000 per step).
- The drive file is separate from the archived forecast (`dashboard/data/drives_*.json`); no archived forecast is modified.
