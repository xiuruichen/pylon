"""Extra free nflverse sources for the opponent-aware drive model and the learned usage model.

Stored per source and season under <data_dir>/extra/, outside raw/ (raw/manifest.json is stamped into frozen runs) and outside pbp/ (the frozen weekly
script rebuilds the shared play-by-play files from its own column list). `plays` is a play-by-play slice WITH play_id, the join key for participation
and charting data.

Coverage differs by source (checked when this was written): participation 2016-2025 (none for the current season), FTN charting 2022 onward,
next-gen stats and PFR advanced stats 2016/2018 onward, depth charts 2016 onward (a different schema from 2025).
"""
import hashlib
import json
from datetime import datetime, timezone

import polars as pl

from nflml.config import settings

EXTRA_DIR = settings.data_dir / "extra"
PLAY_COLS = ["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "home_team", "away_team", "qtr", "down", "ydstogo", "yardline_100",
             "play_type", "yards_gained", "epa", "success", "sack", "interception", "fumble_lost", "complete_pass", "touchdown", "qb_dropback", "pass_attempt",
             "rush_attempt", "air_yards", "two_point_attempt", "penalty"]


def sources(nfl) -> dict:
    """name -> (first season, loader taking a season)."""
    return {
        "plays": (2012, lambda s: _plays(nfl, s)),
        "participation": (2016, lambda s: nfl.load_participation(s)),
        "ftn": (2022, lambda s: nfl.load_ftn_charting(s)),
        "depth": (2016, lambda s: nfl.load_depth_charts(s)),
        "ngs_passing": (2016, lambda s: nfl.load_nextgen_stats(s, stat_type="passing")),
        "ngs_receiving": (2016, lambda s: nfl.load_nextgen_stats(s, stat_type="receiving")),
        "ngs_rushing": (2016, lambda s: nfl.load_nextgen_stats(s, stat_type="rushing")),
        "pfr_pass": (2018, lambda s: nfl.load_pfr_advstats(s, stat_type="pass")),
        "pfr_rush": (2018, lambda s: nfl.load_pfr_advstats(s, stat_type="rush")),
        "pfr_rec": (2018, lambda s: nfl.load_pfr_advstats(s, stat_type="rec")),
        "pfr_def": (2018, lambda s: nfl.load_pfr_advstats(s, stat_type="def")),
    }


def _plays(nfl, s: int) -> pl.DataFrame:
    d = nfl.load_pbp(s)
    return d.select([c for c in PLAY_COLS if c in d.columns]).with_columns(pl.col("season").cast(pl.Int32))


def build_extra(last_season: int = 2026, only: list[str] | None = None) -> dict:
    import nflreadpy as nfl

    EXTRA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"pulled_at": datetime.now(timezone.utc).isoformat(), "sources": {}}
    for name, (first, loader) in sources(nfl).items():
        if only and name not in only:
            continue
        folder = EXTRA_DIR / name
        folder.mkdir(exist_ok=True)
        info = {"seasons": [], "rows": {}, "sha256": {}, "missing": []}
        for s in range(first, last_season + 1):
            try:
                df = loader(s)
            except Exception as e:                       # a season not published yet is expected; anything else is recorded, not hidden
                info["missing"].append({"season": s, "error": str(e)[:120]})
                continue
            if df is None or df.height == 0:
                info["missing"].append({"season": s, "error": "empty"})
                continue
            path = folder / f"season={s}.parquet"
            df.write_parquet(path)
            info["seasons"].append(s)
            info["rows"][str(s)] = df.height
            info["sha256"][str(s)] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest["sources"][name] = info
    (EXTRA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_extra(name: str, seasons: list[int] | None = None) -> pl.DataFrame:
    files = sorted((EXTRA_DIR / name).glob("season=*.parquet"))
    if seasons is not None:
        files = [f for f in files if int(f.stem.split("=")[1]) in seasons]
    if not files:
        raise FileNotFoundError(f"no extra data for {name!r} in {EXTRA_DIR}: run `uv run nflml extra` first")
    frames = [pl.read_parquet(f) for f in files]
    # seasons label the same UTC timestamps with different zone names ("UTC" vs "Etc/UTC"), which polars cannot concatenate: drop the zone, keep the wall time
    frames = [f.with_columns(pl.col(c).dt.replace_time_zone(None) for c, t in f.schema.items() if isinstance(t, pl.Datetime) and t.time_zone) for f in frames]
    return pl.concat(frames, how="diagonal_relaxed")
