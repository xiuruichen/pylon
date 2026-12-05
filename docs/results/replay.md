# Mock-live replay of the production forecast path (T10)

Command: `uv run nflml replay --season 2024 --weeks 5-18` and `... --season 2025 --weeks 5-18 --demo-week 10` (run at clean commit `e4a0a89`, 500 simulations per game).
Exploratory: the replayed seasons were seen during development. Purpose: prove the live pipeline end to end on many real weeks and build a long mock record.

**Procedure for each (season, week):** every result from that week onward is hidden (stat tables lose those rows, schedule scores become null); the training
table and the conformal residual pool are cut to rows strictly before the week; the exact `forecast_core` used for live forecasts runs on the hidden data; the forecast
is stamped as generated the day before the first kickoff, archived with its SHA-256 (`forecasts/replay/`), and scored with the same rules as the live record (only players
who played, only games that kicked off after generation).

| season, weeks | played players scored | stack MAE | consensus MAE | difference (95% CI) | weeks won | 90% band cover | unconditional MAE: stack x P(active) vs consensus x appearance rate |
|---|---|---|---|---|---|---|---|
| 2024, 5-18 | 3,029 | 4.532 | 4.779 | -0.247 [-0.292, -0.195] | 13 of 13 scored weeks | 89.0% | 4.106 vs 4.449 |
| 2025, 5-18 | 2,973 | 4.449 | 4.729 | -0.280 [-0.315, -0.251] | 13 of 13 scored weeks | 88.5% | 3.877 vs 4.274 |

(14 weeks were replayed per season; one week each had no completed eligible games with a scored consensus rank and is not counted.) The stack beat the calibrated
consensus in every scored week, against the simulator alone by -0.109 [-0.171, -0.038] (2024) and -0.173 [-0.223, -0.132] (2025). The pooled replay figures agree with the
walk-forward table (4.473 vs 4.734 over 2024-2026), which is the point: the production path, run as if the future were unknown, reproduces the backtest.

Caveats: week-level confidence intervals from the bootstrap treat weeks as independent blocks; the replayed weeks share one trained table per season, so this is a
consistency and engineering check, not a new confirmatory test. The genuinely prospective record is the 2026 weeks 13-18 holdout (`configs/preregistration_2026_w13_w18.json`).
