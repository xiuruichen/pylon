# Extra free data: participation, FTN charting, next-gen stats, depth charts, PFR advanced stats

Downloaded by `uv run nflml extra` into <data_dir>/extra/ (per source and season, with `manifest.json` hashes), outside raw/ and outside pbp/ so the frozen weekly scripts are unaffected.
`plays` is a play-by-play slice with play_id, the join key for participation and charting.

## Sources and seasons
| source | seasons | rows | notes |
|---|---|---|---|
| plays | 2012-2026 | 707,398 | join key for the others |
| participation | 2016-2025 | 478,989 | formation, personnel, box count, pass rushers, time to throw, pressure; NOT published for the current season |
| ftn | 2022-2026 | 215,699 | play action, motion, RPO, screens, out of pocket, read thrown; 2022 onward |
| depth | 2016-2026 | 1,760,923 | schema changes in 2025 (different columns) |
| ngs_passing | 2016-2026 | 6,332 | weekly aggregates |
| ngs_receiving | 2016-2026 | 15,665 | weekly aggregates |
| ngs_rushing | 2016-2026 | 6,465 | weekly aggregates |
| pfr_pass | 2018-2026 | 5,842 | weekly advanced stats |
| pfr_rush | 2018-2026 | 19,899 | weekly advanced stats |
| pfr_rec | 2018-2026 | 38,584 | weekly advanced stats |
| pfr_def | 2018-2026 | 67,391 | weekly advanced stats |

## Join coverage of scrimmage plays (regular season)
| season | plays | box count | personnel | pass rushers (pass plays) | time to throw (pass plays) | FTN charting |
|---|---|---|---|---|---|---|
| 2012 | 32,412 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 2013 | 32,833 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 2014 | 32,303 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 2015 | 32,499 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| 2016 | 32,287 | 99.9% | 100.0% | 100.0% | 94.2% | 0.0% |
| 2017 | 31,984 | 99.9% | 100.0% | 100.0% | 93.6% | 0.0% |
| 2018 | 31,751 | 99.9% | 100.0% | 100.0% | 93.2% | 0.0% |
| 2019 | 32,045 | 99.9% | 100.0% | 100.0% | 93.3% | 0.0% |
| 2020 | 32,444 | 99.9% | 100.0% | 100.0% | 94.0% | 0.0% |
| 2021 | 33,985 | 99.9% | 100.0% | 100.0% | 93.7% | 0.0% |
| 2022 | 33,649 | 99.9% | 100.0% | 100.0% | 93.3% | 100.0% |
| 2023 | 33,836 | 100.0% | 100.0% | 100.0% | 92.6% | 100.0% |
| 2024 | 33,335 | 100.0% | 100.0% | 100.0% | 92.9% | 100.0% |
| 2025 | 32,813 | 100.0% | 100.0% | 100.0% | 92.9% | 100.0% |
| 2026 | 22,017 | 0.0% | 0.0% | 0.0% | 0.0% | 100.0% |

## Team-tendency features
`team_game_extra()` (src/nflml/backtest/extra_features.py) builds, for every team-game, point-in-time EWMA priors (half-life 6 games) of its own offense (`ex_o_*`: shotgun rate, WR/TE/RB counts, box faced, pass rushers faced, blitz rate faced, pressure allowed, time to throw, no-huddle, motion, play action, RPO, screens, out of pocket) and its own defense (`ex_x_*`: box, pass rushers, blitz, pressure generated, DB/DL/LB counts), plus `ex_n_prior` (earlier games with data) and `ex_gap` (games since the last game that had data).
Limits: participation has no 2026 data and FTN charting starts in 2022, so for 2026 games (and any pre-2022 use of charting features) the priors are stale and `ex_gap` says by how much (12 games by Week 13 of 2026). Any model that uses these features must be evaluated knowing that live 2026 inputs are stale; seasons before 2022 lack the charting columns entirely.
Leakage: `tests/leakage/test_extra_features.py` perturbs one game's participation and charting rows and checks that its own features and all earlier games are unchanged while later games change.
