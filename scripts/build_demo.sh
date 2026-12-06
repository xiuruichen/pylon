#!/usr/bin/env bash
# Build the static demo site (GitHub Pages) from the current dashboard: site/index.html is a single self-contained page (data embedded, no external requests).
# Needs the data directory (the track-record panel reads evaluation files from it). Commit site/ afterwards; .github/workflows/pages.yml publishes it.
set -euo pipefail
cd "$(dirname "$0")/.."
uv run nflml build-dashboard
mkdir -p site
cp dashboard/dist/index.html site/index.html
touch site/.nojekyll
echo "built site/index.html ($(wc -c < site/index.html) bytes)"
