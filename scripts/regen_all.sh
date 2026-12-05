#!/usr/bin/env bash
# Regenerate every simulation-dependent result from the raw tables, deterministically (about 5 minutes on a laptop; needs a few GB of free memory).
# Run from the repo root on a CLEAN working tree so each result file records a clean git SHA:   bash scripts/regen_all.sh
set -u
export PYTHONIOENCODING=utf-8
t0=$(date +%s)
step() { echo "== $1 ($(( $(date +%s) - t0 ))s) head=$(git rev-parse --short HEAD) dirty_src=$(git status --porcelain -- src tests | wc -l)"; }
step walkforward;  uv run nflml walkforward --force
step active-eval;  uv run nflml active-eval
step stacker-v2;   uv run nflml stacker-v2-eval
step prospects;    uv run nflml prospects
step qb-diag;      uv run nflml qb-diag
rm -rf forecasts/replay
step replay-2024;  uv run nflml replay --season 2024 --weeks 5-18 --n-sims 500
step replay-2025;  uv run nflml replay --season 2025 --weeks 5-18 --n-sims 500 --demo-week 10
step ablate;       uv run nflml ablate
step joint;        uv run nflml joint
step figures;      uv run nflml figures
step dashboard;    uv run nflml build-dashboard
step done
