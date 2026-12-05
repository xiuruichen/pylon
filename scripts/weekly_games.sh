#!/usr/bin/env bash
# Weekly game-result forecast (win probability, margin, total) from the FROZEN code (tag prereg-games-2026), in a throwaway worktree.
#
#   bash scripts/weekly_games.sh --dry-run    # forecasts into a scratch folder; archives and commits nothing
#   bash scripts/weekly_games.sh              # real run: archives with SHA-256 into forecasts/games/, verifies, commits
#   add --no-refresh to skip the play-by-play refresh (about 4 minutes)
# Run on FRIDAY EVENING after `uv run nflml ingest`, before the Sunday kickoffs. See configs/preregistration_games_2026.json.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
MAIN="$(pwd)"
TAG="prereg-games-2026"
DRY=0; REFRESH=1
for a in "$@"; do [ "$a" = "--dry-run" ] && DRY=1; [ "$a" = "--no-refresh" ] && REFRESH=0; done

if [ -n "$(git status --porcelain -- src tests configs forecasts)" ]; then
  echo "refusing to run: src/, tests/, configs/ or forecasts/ has uncommitted changes"; exit 1
fi
WT="$(mktemp -d)/wt"
git worktree add -q --detach "$WT" "$TAG"
cleanup() { git -C "$MAIN" worktree remove --force "$WT" >/dev/null 2>&1 || true; }
trap cleanup EXIT
echo "frozen code: $(git -C "$WT" rev-parse --short HEAD) ($TAG)"
( cd "$WT" && uv sync -q )
if [ "$REFRESH" = 1 ]; then ( cd "$WT" && uv run nflml pbp --long > /dev/null ); fi

if [ "$DRY" = 1 ]; then
  SCRATCH="$(mktemp -d)"
  ( cd "$WT" && uv run python -W ignore -c "
from pathlib import Path
from nflml.game_forecast import forecast_games
o = forecast_games(out_dir=Path(r'$SCRATCH'), archive_dir=Path(r'$SCRATCH/arch'))
print('dry run ok:', o['season'], 'week', o['week'], o['model_version'], len(o['games']), 'games, models', ', '.join(o['models']), 'git_dirty', o['git_dirty'])
" )
  echo "scratch output: $SCRATCH (nothing archived or committed)"
  exit 0
fi

( cd "$WT" && uv run nflml games-forecast --archive )
mkdir -p forecasts/games
NEW=0
for f in "$WT"/forecasts/games/games_*.json; do
  b="$(basename "$f")"
  if [ ! -f "forecasts/games/$b" ]; then
    cp "$f" "forecasts/games/$b"
    ( cd forecasts/games && printf '%s *%s\n' "$(sha256sum "$b" | cut -d' ' -f1)" "$b" >> SHA256SUMS )
    echo "archived $b"; NEW=1
  fi
done
[ "$NEW" = 1 ] || { echo "no new game forecast was produced"; exit 1; }
( cd forecasts/games && sha256sum -c SHA256SUMS )
git add forecasts/games
git commit -q -m "Archive 2026 game forecast (frozen code $TAG)"
echo "committed: $(git rev-parse --short HEAD)"
