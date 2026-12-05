#!/usr/bin/env bash
# Weekly live forecast from the FROZEN code (tag prereg-2026-r2), run in a throwaway git worktree so your working tree and branch are never switched.
#
#   bash scripts/weekly_forecast.sh --dry-run   # builds the worktree, forecasts into a scratch folder; archives and commits nothing
#   bash scripts/weekly_forecast.sh             # real run: forecasts the next unplayed week, archives it, appends its SHA-256, verifies, commits
#
# Do this on FRIDAY EVENING, after the new FantasyPros scrape (the script prints the latest scrape date) and before the Sunday kickoffs,
# after `uv run nflml ingest` (the 2026 walk-forward rebuild runs inside this script, with the frozen code). See configs/preregistration_2026_w13_w18.addendum.md.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
MAIN="$(pwd)"
TAG="prereg-2026-r2"
DRY=0
[ "${1:-}" = "--dry-run" ] && DRY=1

if [ -n "$(git status --porcelain -- src tests configs forecasts)" ]; then
  echo "refusing to run: src/, tests/, configs/ or forecasts/ has uncommitted changes"; exit 1
fi
WT="$(mktemp -d)/wt"
git worktree add -q --detach "$WT" "$TAG"
cleanup() { git -C "$MAIN" worktree remove --force "$WT" >/dev/null 2>&1 || true; }
trap cleanup EXIT
echo "frozen code: $(git -C "$WT" rev-parse --short HEAD) ($TAG); worktree: $WT"
( cd "$WT" && uv sync -q )
echo "consensus archive (latest scrape date should be this Friday):"
ECR_INFO="$( cd "$WT" && uv run nflml audit-ecr 2>/dev/null || true )"
printf '%s\n' "$ECR_INFO" | sed -n '2p'

if [ "$DRY" = 1 ]; then
  SCRATCH="$(mktemp -d)"
  ( cd "$WT" && uv run python -W ignore -c "
from pathlib import Path
from nflml.forecast import forecast_week
o = forecast_week(300, out_dir=Path(r'$SCRATCH'), archive_dir=Path(r'$SCRATCH/arch'))
print('dry run ok:', o['season'], 'week', o['week'], o['model_version'], len(o['players']), 'players, stack_source', o['stack_source'], 'git_dirty', o['git_dirty'])
" )
  echo "scratch output: $SCRATCH (nothing archived or committed)"
  exit 0
fi

# Rebuild the 2026 walk-forward rows with the FROZEN code (never with master), so the stacker trains on a table the frozen code produced.
( cd "$WT" && uv run nflml walkforward --seasons 2026 --force )
( cd "$WT" && uv run nflml forecast --archive )
NEW=0
for f in "$WT"/forecasts/live/forecast_*.json; do
  b="$(basename "$f")"
  if [ ! -f "forecasts/live/$b" ]; then
    cp "$f" "forecasts/live/$b"
    cp "$WT/dashboard/data/$b" "dashboard/data/$b"
    ( cd forecasts/live && printf '%s *%s\n' "$(sha256sum "$b" | cut -d' ' -f1)" "$b" >> SHA256SUMS )
    echo "archived $b"
    NEW=1
  fi
done
[ "$NEW" = 1 ] || { echo "no new forecast was produced"; exit 1; }
( cd forecasts/live && sha256sum -c SHA256SUMS )
git add forecasts/live dashboard/data
git commit -q -m "Archive 2026 live forecast (frozen code $TAG)"
echo "committed: $(git rev-parse --short HEAD). Push nothing until you have checked forecasts/live/SHA256SUMS."
