#!/usr/bin/env bash
# Build the static demo site (GitHub Pages): the React UI from web/ at site/, and the classic single-file dashboard at site/classic/.
# Needs the data directory (the track-record panel reads evaluation files from it) and Node 20+. Commit site/ afterwards;
# .github/workflows/pages.yml publishes it. Everything is same-origin and static: no external requests.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run nflml build-dashboard
mkdir -p site/classic
cp dashboard/dist/index.html site/classic/index.html
uv run nflml export-web >/dev/null
(cd web && { [ -d node_modules ] || npm ci; } && npm run build)
# replace only the files this build owns, keep site/classic and .nojekyll
rm -rf site/assets site/data
cp -r web/dist/assets site/assets
cp -r web/dist/data site/data
cp web/dist/index.html site/index.html
[ -f web/dist/favicon.svg ] && cp web/dist/favicon.svg site/favicon.svg
touch site/.nojekyll
echo "built site/ (React UI) and site/classic/index.html ($(wc -c < site/classic/index.html) bytes)"
