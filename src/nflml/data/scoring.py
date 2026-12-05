"""PPR fantasy scoring. Must reproduce nflverse `fantasy_points_ppr` exactly (golden test)."""
import polars as pl

PPR_WEIGHTS: dict[str, float] = {
    "passing_yards": 0.04,
    "passing_tds": 4.0,
    "passing_interceptions": -2.0,
    "passing_2pt_conversions": 2.0,
    "rushing_yards": 0.1,
    "rushing_tds": 6.0,
    "rushing_2pt_conversions": 2.0,
    "receptions": 1.0,
    "receiving_yards": 0.1,
    "receiving_tds": 6.0,
    "receiving_2pt_conversions": 2.0,
    "sack_fumbles_lost": -2.0,
    "rushing_fumbles_lost": -2.0,
    "receiving_fumbles_lost": -2.0,
    "special_teams_tds": 6.0,
}


def ppr_points(weights: dict[str, float] = PPR_WEIGHTS) -> pl.Expr:
    return pl.sum_horizontal(
        [pl.col(c).fill_null(0) * w for c, w in weights.items()]
    ).alias("ppr_points")
