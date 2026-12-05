# Does athleticism add anything beyond draft capital? (prospect model)

Command: `uv run nflml ingest --tables combine,draft_picks,players,player_stats_early` then `uv run nflml prospects`.

**Question (pre-specified in `backtest/prospect_eval.py` before any result):** for drafted QB/RB/WR, do combine measurements
(40-yard dash, vertical, broad jump, cone, shuttle, bench, speed score, missing-drill flags) improve out-of-sample prediction of
rookie-year PPR points (16-game scale) beyond draft slot?

**Design:** 1,759 drafted QB/RB/WR, classes 2000-2026 (84% have a combine row, 77% a 40 time, 95% join to weekly stats; a drafted
player with no rookie-year stat line scores 0). Walk-forward by draft class: each class from 2008 to 2025 is predicted by per-position
ridge regression trained only on earlier classes (n = 1,180 predictions). Features are draft-time information only (a leakage test
scrambles all NFL outcomes and checks every feature is unchanged). Uncertainty by bootstrap over whole draft classes.

| model (features) | RMSE (pts) | Spearman |
|---|---|---|
| M0 position mean | 75.6 | 0.125 |
| M1 draft capital (log pick) | **59.5** | **0.649** |
| M2 capital + age + body | 59.7 | 0.637 |
| M3 capital + athletic testing | 60.3 | 0.587 |
| M4 everything | 60.4 | 0.579 |

RMSE differences vs capital alone (95% CI, class bootstrap): M3 - M1 = +0.79 [-0.08, 1.67]; M4 - M1 = +0.93 [-0.08, 1.99]; M2 - M1 = +0.16 [-0.05, 0.38]; capital vs position mean = -16.1 [-18.5, -13.7].
Draft slot explains about 38% of the variance in rookie-year points (1 - (59.5/75.6)^2).

**Result: no evidence that athleticism helps beyond draft capital; for late picks (pick > 100, n = 717) adding it makes predictions
worse (+2.08 [0.68, 3.75]).** Round-1 picks (n = 159) and each position individually are neutral with wide intervals. The result is
stable across ridge strengths 2-2000 (M3 never beats M1 by more than noise). Interpretation: NFL teams already priced the combine
into the pick, so the pick carries what the testing numbers do; extra regression coefficients mostly fit noise at this sample size.

**Unmatched ids:** 86 of 1,701 drafted prospects through 2025 (5%) could not be joined to a weekly-stats player id and were scored as 0 points by construction. Excluding them (n = 1,169 test prospects) leaves the conclusion unchanged:
RMSE 59.62 (capital) vs 60.45 (capital + athletic testing), +0.84 [-0.00, 1.70]. (Run at clean commit `98d497a`; the main numbers above are identical in that run.)

**Limits:** one outcome (rookie-year points), linear models, 1,180 test prospects; interactions (e.g., speed only for small receivers)
and later-career outcomes are untested; skipped drills were treated as informative flags and still did not help.

**Also produced:** nearest historical comps (5 per prospect, earlier classes only) and a 2-D position-specific embedding for the
dashboard (`dashboard/data/prospects.json`, classes 2016+).
