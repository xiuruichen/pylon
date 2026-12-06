# Wire updates (stacker-v2-wire)

Each file is the archived stacker-v2 forecast for a week with P(active) replaced for players the official NFL injury report designates (questionable, doubtful, out), using the share of such players who played in 2020-2024. The simulator, stack and bands are copied unchanged. Players whose game had already kicked off at generation time are copied unchanged and marked `locked`; they are excluded from scoring.

Files are immutable and named with the UTC generation time. `SHA256SUMS` records their digests. They are kept apart from `forecasts/live/`, which holds the pre-registered record. These updates are not part of the pre-registration and can only be evaluated going forward: no timestamped injury-report history exists before capture began on 2026-12-06. Score a week with `nflml wire-score`.
