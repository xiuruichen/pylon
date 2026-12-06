# The wire: injury-report capture, change feed and a prospective update

Status: built 2026-12-06. Prospective only: there is no timestamped injury-report history from before capture began, so none of this can be backtested.

## What was added

- **Capture** (`nflml wire-poll`, `nflml wire-watch`): fetches the official NFL injury report page (nfl.com/injuries), ESPN's public injuries JSON and Sleeper's player file, and stores each change with the UTC time the poller first saw it. Raw payloads and normalized rows go under `<data dir>/wire/`, outside git (ESPN alone is about 9 MB a fetch). An unchanged page is logged but not stored again. The official page and ESPN are polled at most every 5 minutes (the watcher defaults to 10), and Sleeper at most once a day, as its documentation asks. nfl.com's robots.txt does not disallow `/injuries/`. After a failed fetch the watcher waits longer, up to an hour.
- **Change feed** (`nflml wire-build`): compares consecutive snapshots of each source and writes `dashboard/data/wire.json`: events (listed, cleared, downgraded, upgraded, practice level changed, body part changed), the current board, each player's sequence of official-report states this week, and capture health. The first snapshot of a source is a baseline, not an event, and a new week's report starts a new baseline.
- **Player join**: sources are joined to nflverse ids by id where the source gives one (ESPN, Sleeper) and by exact team and normalized name otherwise. A name that matches no one or more than one player stays unmatched and is counted (11 of the listed players on the first build, all linemen or specialists). There is no fuzzy matching.
- **Wire tab** in the dashboard: the feed, the board, a per-player view with the official report's practice and status sequence, and status chips in the forecast table. Only status, practice level, body part and times are shown. ESPN and Sleeper commentary text is not stored or displayed.
- **stacker-v2-wire** (`nflml wire-update`, `nflml wire-score`): see below.

## Live tab (scores and fantasy points during games)

The Live tab polls ESPN's public scoreboard every 20 seconds and a game's box score every 40 seconds while that game is live, from the viewer's browser (ESPN allows cross-origin reads). It shows scores, clock, down and distance, possession, red zone, ESPN's live win probability against the model's pre-game probability, a pace-to-total line against the Vegas total, scoring plays (type, team, score), and a board of forecast players with their points so far against the pre-game stack and its 50% and 90% ranges. A tape records score changes, kickoffs, halftimes and finals seen during the session; it is not stored. Forecast game cards get a live score chip.

- **Opt-in.** The page makes no external request until GO LIVE is pressed; this was checked in a browser (zero requests before, ESPN only after). ESPN's endpoints are unofficial and may change or disappear.
- **Points are box-score points.** They use passing, rushing and receiving yards and touchdowns, receptions, interceptions thrown and lost fumbles. Two-point conversions and return scores are not counted, so they can differ from official fantasy totals. Box-score lines are linked to forecast players by ESPN athlete id (taken from nflverse's id table), never by name.
- **Nothing here changes an archived forecast or a score.** The official scoring still uses nflverse after the week (`nflml score-week`).
- **Not done:** no server and no scheduled job; the public page has no live data unless a viewer presses the button.

## What the time column means

Times are when this poller first saw a state, not when the team or league published it. The gap is at most the polling interval while the watcher runs, and unbounded while it does not. Releases that happened while no poller ran are not recoverable.

## stacker-v2-wire

The archived stacker-v2 forecast is copied unchanged except for P(active), which is replaced for players the official report designates as questionable, doubtful or out. The new value is the share of players with the same designation, practice level and position who played in 2020-2024 (shrunk toward the designation-level rate with weight 10). The simulator, the stack and the bands are not re-run. An ESPN "out" newer than the forecast is used only when the official page does not list the player.

Rules that limit what it can claim:

- It only applies from a report that carries game-status designations (at least 10 players with one). A Wednesday or Thursday practice-only report is outside what P(active) was trained on and changes nothing; those releases appear in the feed only.
- A player whose game had kicked off at generation time is left as it was and excluded from scoring.
- Each update is a new immutable file in `forecasts/wire/` with its own `SHA256SUMS`. It is not written to `forecasts/live/`, and it is not part of the pre-registration (`configs/preregistration_2026_w13_w18.addendum.md`). Scoring uses Brier score and log loss of P(active) before and after the update, on unlocked players in finished games, for the changed players and for all unlocked players.
- The first update (Week 13, generated 2026-12-06 18:37 UTC, before the 4:05 pm kickoffs) changed 18 players' probabilities: 10 listed out, 8 questionable. At the time of the original forecast the raw injury `status` stored for all 10 of the out players was empty, and their archived chances of playing ranged from 0.15 to 0.89 (mean 0.50). So the archived forecast did not have the Out designations, whatever the reason.

## A defect found while building this: no report timestamps in 2025 and 2026

The nflverse injuries table no longer carries `date_modified` for 2025 and 2026 (it is null in every row; earlier seasons have it). The P(active) feature code builds its `listed` flag from that timestamp, so `listed` is false for every 2025 and 2026 row, including players who are on the report. Training seasons up to 2024 have it. This is a train/serve difference of the kind recorded for games-v1, and it may have lowered the model's use of injury designations for 2025 and 2026 rows. It was not measured here and the frozen model was not changed. The Friday runbook is unaffected, but `nflml ingest` should not be assumed to restore the column. Any later P(active) work should rebuild `listed` from the report's presence, not from a timestamp.

## Not done

- Game-day inactive lists are not a separate source. The official report page and ESPN are the only inputs; ESPN's `out` entries after the forecast are used, its commentary text is not.
- No scheduled job commits captures to GitHub. The watcher runs on the author's machine; a scheduled job would commit under another identity and add churn, so it is left as the author's decision.
- The 32 team sites are not scraped; nfl.com already covers every team.
