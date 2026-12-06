# Repository About text, topics and demo setup (for the owner to apply)

These are settings on github.com that cannot be changed from the command line without an authenticated client, so they are listed here to copy.

**About (description):** Calibrated, pre-registered NFL forecasting: player and game simulators, Bayesian ratings, conformal intervals, benchmarked against the Vegas line, with hash-archived live forecasts and the negative results.

**Website:** the Pages URL once enabled (see below).

**Topics:** nfl, forecasting, sports-analytics, fantasy-football, bayesian, conformal-prediction, simulation, reproducible-research, python

## Enable the demo site
1. Repository Settings, Pages, Build and deployment, Source: **GitHub Actions**.
2. Repository Settings, Secrets and variables, Actions, Variables: add `PAGES_ENABLED` = `true`.
3. Actions, `pages`, Run workflow (or push a change under `site/`). The site is the single self-contained page `site/index.html`; it makes no external requests.
4. To refresh the demo after new forecasts: `bash scripts/build_demo.sh`, commit `site/`, push.
