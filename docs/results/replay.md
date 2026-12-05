# Mock-live replay of the production forecast path (T10)

Command: `uv run nflml replay --season 2024 --weeks 5-18` and `... --season 2025 --weeks 5-18 --demo-week 10` (500 simulations per game; deterministic code; the 2024 run is stamped `98d497a`, the 2025 run `b0d96ba`, both clean).
Exploratory: the replayed seasons were seen during development. Purpose: prove the live pipeline end to end on many real weeks and build a long mock record.

**Procedure for each (season, week):** every result from that week onward is hidden (stat tables lose those rows, schedule scores become null); the training table and the conformal residual pool are cut
to rows strictly before the week; the exact `forecast_core` used for live forecasts runs on the hidden data; the forecast is stamped as issued the evening before the main (Sunday) slate, archived with its
SHA-256 (`forecasts/replay/`), and scored with the same rules as the live record (only players who played, only games that kicked off after generation, so Thursday games drop out as in the live Friday procedure).

| season, weeks | played players scored | stack MAE | consensus MAE | difference (95% CI) | weeks won | 90% band cover | unconditional MAE: stack x P(active) vs consensus x appearance rate |
|---|---|---|---|---|---|---|---|
| 2024, 5-18 | 2,841 | 4.554 | 4.797 | -0.243 [-0.289, -0.185] | 13 of 13 scored weeks | 89.0% | 4.123 vs 4.465 |
| 2025, 5-18 | 2,896 | 4.448 | 4.730 | -0.282 [-0.316, -0.255] | 13 of 13 scored weeks | 87.8% | 3.871 vs 4.266 |

14 weeks were replayed per season; 13 per season have a completed eligible game with a scored consensus rank (the 14th, week 18, has none and is not counted), so 26 weeks are scored in total. The stack beat the
calibrated consensus in all 26, and the simulator alone by -0.101 [-0.174, -0.020] (2024) and -0.156 [-0.210, -0.114] (2025). The pooled replay figures agree with the walk-forward table (4.472 vs 4.734 over 2024-2026),
which is the point: the production path, run as if the future were unknown, reproduces the backtest.

Caveats: week-level bootstrap intervals treat weeks as independent blocks; the replayed weeks share one trained table per season, so this is a consistency and engineering check, not a new confirmatory test; the
replay uses the Friday consensus scrape and the last pre-gameday injury report, which is what the stamp (Saturday evening) represents. The genuinely prospective record is the 2026 weeks 13-18 holdout
(`configs/preregistration_2026_w13_w18.json` and its addendum).
