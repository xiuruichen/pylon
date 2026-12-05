"""Guards against two failures that actually happened: source files hidden by an over-broad .gitignore rule, and
a simulator whose draw order depended on unordered group_by output."""
import shutil
import subprocess

import pytest

from nflml.config import ROOT


@pytest.mark.skipif(shutil.which("git") is None or not (ROOT / ".git").exists(), reason="needs a git checkout")
def test_no_ignored_files_hide_in_tracked_trees():
    out = subprocess.run(["git", "ls-files", "--others", "--ignored", "--exclude-standard", "src", "tests", "configs", "docs", "forecasts", "dashboard"],
                         cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    hidden = [f for f in out if "__pycache__" not in f and not f.endswith(".pyc") and not f.startswith("dashboard/dist/") and not f.startswith(".")]
    assert not hidden, f"ignored but present (would be missing from a clone): {hidden}"


def test_gitignore_has_no_bare_data_rule():
    rules = [ln.strip() for ln in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()]
    assert "data/" not in rules and "data" not in rules   # a bare rule also ignores src/nflml/data and dashboard/data


def test_primary_qb_share_samples_are_sorted():
    import polars as pl

    from nflml.models.sim.player_engine import _primary_qb_shares

    df = pl.DataFrame({"position": ["QB"] * 6, "season": [2020] * 6, "week": [1, 2, 3, 4, 5, 6], "team": list("ABCDEF"),
                       "att_share": [0.99, 0.6, 1.0, 0.8, 0.95, 0.7]})
    s = _primary_qb_shares(df)
    assert (s[:-1] <= s[1:]).all()
