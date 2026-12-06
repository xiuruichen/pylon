#!/usr/bin/env bash
# Clean-clone reproduction: fresh clone, fresh environment, empty data directory; ingest, play-by-play, tests, and the games evaluation (development + validation).
# Usage: bash scripts/clean_clone_check.sh <work_dir>      Log: <work_dir>/repro.log ; key output: <work_dir>/games_eval.txt
set -euo pipefail
W="${1:?work dir}"
rm -rf "$W" && mkdir -p "$W/data" && cd "$W"
git clone --quiet https://github.com/xiuruichen/pylon.git repo
cd repo
echo "commit $(git rev-parse HEAD)"
export NFLML_DATA_DIR="$W/data"
uv sync --quiet
uv run nflml ingest
uv run nflml pbp --long
uv run pytest -q
uv run nflml games-eval --first 2018 --last 2024 --tag clean_clone | tee "$W/games_eval.txt"
