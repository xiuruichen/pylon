# Repository About text, topics and demo setup (for the owner to apply)

These are settings on github.com that cannot be changed from the command line without an authenticated client, so they are listed here to copy.

**About (description):** Calibrated, pre-registered NFL forecasting: player and game simulators, Bayesian ratings, conformal intervals, benchmarked against the Vegas line, with hash-archived live forecasts and the negative results.

**Website:** the Pages URL once enabled (see below).

**Topics:** nfl, forecasting, sports-analytics, fantasy-football, bayesian, conformal-prediction, simulation, reproducible-research, python

## Enable the demo site
1. Repository Settings, Pages, Build and deployment, Source: **GitHub Actions**.
2. Repository Settings, Secrets and variables, Actions, Variables: add `PAGES_ENABLED` = `true`.
3. Actions, `pages`, Run workflow (or push a change under `site/`). The site is the React interface built from `web/` (`site/index.html`, `site/assets/`, and the data files in `site/data/`); the earlier single-file dashboard is kept at `site/classic/index.html`. Everything is same-origin and static: no external requests. It must be served over http (GitHub Pages does this); opening `site/index.html` from disk will not load the data.
4. To refresh the demo after new forecasts: `bash scripts/build_demo.sh` (needs Node 20+ and the local data directory), commit `site/` and `web/public/data/`, push.
