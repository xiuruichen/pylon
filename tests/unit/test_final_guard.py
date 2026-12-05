import pytest

from nflml.backtest import final
from nflml.tracking.locks import assert_not_test


def test_test_seasons_blocked_without_flag():
    with pytest.raises(RuntimeError, match="locked TEST"):
        assert_not_test([2021, 2022])
    assert_not_test([2021]); assert_not_test([2022], allow_test=True)


def test_final_refuses_when_locked(tmp_path, monkeypatch):
    lock = tmp_path / "FINAL_TEST.lock"
    lock.write_text("x")
    monkeypatch.setattr(final, "LOCK", lock)
    with pytest.raises(RuntimeError, match="locked"):
        final.run_final()


def test_final_refuses_dirty_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(final, "LOCK", tmp_path / "none.lock")
    monkeypatch.setattr(final, "_git", lambda *a: "M src/x.py" if a[0] == "status" else "")
    with pytest.raises(RuntimeError, match="dirty"):
        final.run_final()
