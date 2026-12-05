"""Audit of FantasyPros weekly ECR as a point-in-time benchmark source."""
import polars as pl

from nflml.backtest.dataset import attach_ecr, build_dataset
from nflml.config import settings


def audit() -> str:
    ecr = pl.read_parquet(settings.raw_dir / "ff_rankings.parquet").filter(
        pl.col("page_type").is_in(["weekly-qb", "weekly-rb", "weekly-wr"])
    )
    d = attach_ecr(build_dataset()).filter(pl.col("season") >= 2020)
    cov = (
        d.group_by("season")
        .agg(
            pl.len().alias("player_games"),
            pl.col("ecr_rank").is_not_null().mean().round(3).alias("matched_frac"),
            pl.col("scrape_date").n_unique().alias("scrape_dates"),
            (pl.col("gameday") - pl.col("scrape_date")).dt.total_days().median().alias("median_age_days"),
        )
        .sort("season")
    )
    wk = (
        d.filter(pl.col("season") >= 2022)
        .group_by("season", "week")
        .agg(pl.col("ecr_rank").is_not_null().mean().alias("f"))
        .filter(pl.col("f") < 0.25)
        .sort("season", "week")
    )
    lines = [
        "# ECR audit",
        f"Weekly QB/RB/WR ECR rows: {ecr.height:,}; scrape dates {ecr['scrape_date'].min()} to {ecr['scrape_date'].max()}.",
        "",
        "## Coverage of QB/RB/WR player-games by season",
        "| season | player_games | matched_frac | scrape_dates | median_age_days |",
        "|---|---|---|---|---|",
        *[
            f"| {r['season']} | {r['player_games']} | {r['matched_frac']} | {r['scrape_dates']} | {r['median_age_days']} |"
            for r in cov.to_dicts()
        ],
        "",
        "## Test-season weeks with almost no ECR (<25% matched; excluded from the ECR comparison)",
        ", ".join(f"{r['season']} wk{r['week']}" for r in wk.to_dicts()) or "none",
        "",
        "## Point-in-time guarantees",
        "- Each row carries its own `scrape_date`; the join takes the latest scrape strictly before the game's gameday and at most 5 days old; Thursday games get none (tested).",
        "- Immutability VERIFIED (2026-12-04): dynastyprocess/data commit 2d10515b8f (2024-12-27) is real parquet; its 25,474 weekly QB/RB/WR rows (scrape dates up to 2024-12-27) match the current file exactly: 0 added, 0 dropped, 0 changed.",
        "- Not done: Wayback Machine spot-check; 2025+ rows only have the one-snapshot guarantee from their own scrape_date.",
        "- Archive starts 2019-12-27, so ECR is usable for seasons 2020 onward only.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    text = audit()
    out = settings.data_dir / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "ecr_audit.md").write_text(text, encoding="utf-8")
    print(text)
