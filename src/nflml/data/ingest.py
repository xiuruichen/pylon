"""Pull nflverse tables to raw parquet with a pull-date + sha256 manifest."""
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import nflreadpy as nfl
import polars as pl

from nflml.config import settings

SEASONS = list(range(2012, 2027))

def _ff_opp(s):
    return nfl.load_ff_opportunity(seasons=s, stat_type="weekly", model_version="latest")


def _ecr(_s):
    r = nfl.load_ff_rankings(type="all")
    return r.with_columns(pl.col("scrape_date").str.to_date())


LOADERS = {
    "player_stats": lambda s: nfl.load_player_stats(s),
    "schedules": lambda s: nfl.load_schedules(s),
    "ff_opportunity": _ff_opp,
    "injuries": lambda s: nfl.load_injuries(s),
    "snap_counts": lambda s: nfl.load_snap_counts(s),
    "team_stats": lambda s: nfl.load_team_stats(s),
    "ff_playerids": lambda _s: nfl.load_ff_playerids(),
    "ff_rankings": _ecr,
}

# Additive tables for the prospect model (overnight phase): ingested individually with `nflml ingest --tables ...`
# so the core tables' hashes stay frozen. They are NOT part of the default ingest run's frozen-manifest guarantee.
EXTRA_LOADERS = {
    "combine": lambda _s: nfl.load_combine(),
    "draft_picks": lambda _s: nfl.load_draft_picks(),
    "players": lambda _s: nfl.load_players(),
    "player_stats_early": lambda _s: nfl.load_player_stats(list(range(1999, 2012))),
}
LOADERS.update(EXTRA_LOADERS)
DEFAULT_TABLES = [k for k in LOADERS if k not in EXTRA_LOADERS]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ingest(tables: list[str] | None = None, seasons: list[int] = SEASONS) -> dict:
    settings.raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = settings.raw_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    from nflml.data.schemas import PLAYER_STATS, SCHEDULES

    guards = {"player_stats": PLAYER_STATS, "schedules": SCHEDULES}
    for name in tables or DEFAULT_TABLES:
        df: pl.DataFrame = LOADERS[name](seasons)
        if name in guards:
            guards[name].validate(df)
        out = settings.raw_dir / f"{name}.parquet"
        df.write_parquet(out)
        manifest[name] = {
            "rows": df.height,
            "pulled_at": datetime.now(timezone.utc).isoformat(),
            "sha256": _sha256(out),
            "seasons": [min(seasons), max(seasons)],
        }
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    print(json.dumps(ingest(), indent=2))
