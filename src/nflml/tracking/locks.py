"""Guard the locked test seasons (2022+). Test evaluation requires an explicit allow flag."""
TEST_FIRST_SEASON = 2022


def assert_not_test(seasons: list[int], allow_test: bool = False) -> None:
    if not allow_test and any(s >= TEST_FIRST_SEASON for s in seasons):
        raise RuntimeError(
            f"Seasons {sorted(s for s in seasons if s >= TEST_FIRST_SEASON)} are the locked TEST split. "
            "Run only the pre-registered final evaluation with allow_test=True."
        )
