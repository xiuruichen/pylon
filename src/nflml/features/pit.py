"""Point-in-time helpers: every feature at row i uses only rows strictly before i for that entity."""
import polars as pl

ORDER = ["season", "week"]


def ewma_prior(df: pl.DataFrame, value: str, by: str, half_life: float, name: str) -> pl.DataFrame:
    """Exponentially weighted mean of the entity's PRIOR observations (half-life counted in games).

    Rows must be unique per (by, season, week). Null where the entity has no history.
    """
    df = df.sort([by, *ORDER])
    return df.with_columns(
        pl.col(value)
        .shift(1)
        .ewm_mean(half_life=half_life, ignore_nulls=True, min_samples=1)
        .over(by)
        .alias(name)
    )


def expanding_group_mean_prior(
    df: pl.DataFrame, value: str, group: str, name: str
) -> pl.DataFrame:
    """Mean of `value` over all rows in `group` from strictly earlier (season, week)."""
    agg = (
        df.group_by([group, *ORDER])
        .agg(pl.col(value).sum().alias("_s"), pl.len().alias("_n"))
        .sort([group, *ORDER])
        .with_columns(
            pl.col("_s").cum_sum().shift(1).over(group).fill_null(0).alias("_cs"),
            pl.col("_n").cum_sum().shift(1).over(group).fill_null(0).alias("_cn"),
        )
        .with_columns(pl.when(pl.col("_cn") > 0).then(pl.col("_cs") / pl.col("_cn")).alias(name))
        .select([group, *ORDER, name])
    )
    return df.join(agg, on=[group, *ORDER], how="left")
