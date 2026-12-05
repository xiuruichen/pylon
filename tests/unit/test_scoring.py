import polars as pl

from nflml.data.scoring import ppr_points


def test_ppr_simple_line():
    df = pl.DataFrame(
        {
            "passing_yards": [300],
            "passing_tds": [2],
            "passing_interceptions": [1],
            "passing_2pt_conversions": [0],
            "rushing_yards": [20],
            "rushing_tds": [0],
            "rushing_2pt_conversions": [0],
            "receptions": [0],
            "receiving_yards": [0],
            "receiving_tds": [0],
            "receiving_2pt_conversions": [0],
            "sack_fumbles_lost": [0],
            "rushing_fumbles_lost": [0],
            "receiving_fumbles_lost": [0],
            "special_teams_tds": [0],
        }
    )
    # 300*.04 + 2*4 - 2 + 20*.1 = 12 + 8 - 2 + 2 = 20
    assert df.select(ppr_points())["ppr_points"][0] == 20.0
