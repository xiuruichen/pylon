"""Slim play-by-play table for the drive model.

Stored in <data_dir>/pbp/, NOT in raw/: raw/manifest.json is stamped into every result and read by the frozen live forecast, and
adding a table there would change those stamps. Seasons are loaded one at a time and cut to the needed columns before
concatenation (full play-by-play has ~370 columns and several seasons exhausted memory on this machine before).
"""
import hashlib
import json
from datetime import datetime, timezone

import polars as pl

from nflml.config import settings

PBP_DIR = settings.data_dir / "pbp"
PBP_FILE = PBP_DIR / "pbp_slim.parquet"
FIRST_SEASON = 2016
COLS = [
    "season", "week", "season_type", "game_id", "posteam", "defteam", "drive", "fixed_drive", "fixed_drive_result", "qtr",
    "down", "ydstogo", "yardline_100", "play_type", "yards_gained", "complete_pass", "interception", "fumble_lost", "sack",
    "touchdown", "field_goal_result", "kick_distance", "air_yards", "penalty", "two_point_attempt", "qb_kneel", "qb_spike",
    "half_seconds_remaining", "safety", "first_down", "penalty_team", "penalty_yards", "first_down_penalty",
    "epa", "success", "wp", "posteam_type", "home_team", "away_team", "rush_attempt", "pass_attempt", "qb_dropback", "cpoe", "fumble",
    "passer_player_id", "rusher_player_id", "receiver_player_id", "passer_player_name", "receiver_player_name", "rusher_player_name",
]


PBP_LONG_FILE = PBP_DIR / "pbp_2012.parquet"   # longer history (matches the raw schedules) for the game-results models; the drive model keeps the 2016+ file
LONG_FIRST_SEASON = 2012


def build_pbp(last_season: int = 2026, long: bool = False) -> dict:
    import nflreadpy as nfl

    PBP_DIR.mkdir(parents=True, exist_ok=True)
    first, out = (LONG_FIRST_SEASON, PBP_LONG_FILE) if long else (FIRST_SEASON, PBP_FILE)
    parts = []
    for s in range(first, last_season + 1):
        d = nfl.load_pbp(s)
        parts.append(d.select([c for c in COLS if c in d.columns]).with_columns(pl.col("season").cast(pl.Int32)))
        del d
    df = pl.concat(parts, how="diagonal_relaxed")
    df.write_parquet(out)
    manifest = {"built_at": datetime.now(timezone.utc).isoformat(), "rows": df.height, "seasons": [first, last_season],
                "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "columns": df.columns}
    (PBP_DIR / ("manifest_2012.json" if long else "manifest.json")).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_pbp(long: bool = False) -> pl.DataFrame:
    f = PBP_LONG_FILE if long else PBP_FILE
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing: run `uv run nflml pbp{' --long' if long else ''}` first")
    return pl.read_parquet(f)
