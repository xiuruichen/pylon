# Pylon NFL forecast record

This dataset is the audit trail of the Pylon forecasting project (https://github.com/xiuruichen/pylon).

- `forecasts/live/` and `forecasts/games/`: prospective forecasts, each written before the games it covers and never regenerated. `SHA256SUMS` in each folder lets anyone check that a file is unchanged (`sha256sum -c SHA256SUMS`).
- `forecasts/replay/`: Stacker-v2 forecasts for 2024 and 2025 weeks produced after the fact using only information available before each week. They are replays, not prospective forecasts, and should be read that way.
- `results/final_test_2022_2025.json`: the locked 2022 to 2025 test of the fantasy model against expert consensus and simple baselines; `results/final_preregistration_2026.json`: the frozen plan for the 2026 holdout.
- `results/bayes_ratings.json` and `results/decisions_mdp.json`: machine-readable outputs behind the write-ups in the repository.

Games are scored only after they are played; the repository's `docs/results/` explains every comparison, including the negative ones. The games forecast file carries the public closing lines used as the benchmark.
