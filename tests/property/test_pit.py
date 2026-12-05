import polars as pl
from hypothesis import given, settings, strategies as st

from nflml.features.pit import ewma_prior


@settings(max_examples=40, deadline=None)
@given(st.lists(st.floats(0, 50), min_size=2, max_size=20))
def test_ewma_prior_first_null_and_no_self_use(vals):
    df = pl.DataFrame(
        {"p": ["a"] * len(vals), "season": [2020] * len(vals), "week": list(range(1, len(vals) + 1)), "v": vals}
    )
    out = ewma_prior(df, "v", "p", 4.0, "f").sort("week")
    assert out["f"][0] is None
    bumped = df.with_columns(pl.when(pl.col("week") == len(vals)).then(pl.col("v") + 1000).otherwise(pl.col("v")).alias("v"))
    out2 = ewma_prior(bumped, "v", "p", 4.0, "f").sort("week")
    assert out["f"][-1] == out2["f"][-1]  # changing the current value cannot move its own feature
