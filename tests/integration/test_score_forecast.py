"""score_forecast must work on the current schema and on the legacy v1 schema (no bands / appearance-rate field), and must refuse
to credit games that kicked off before the forecast's generation date."""
import json

import polars as pl
import pytest

from nflml.backtest.live_score import score_forecast
from nflml.config import ROOT, settings

REPLAY = ROOT / "forecasts" / "replay" / "forecast_2025_w10_stacker-v2_replay.json"
pytestmark = pytest.mark.skipif(not REPLAY.exists() or not (settings.raw_dir / "player_stats.parquet").exists(), reason="needs replay file and data")


def _forecast():
    return json.loads(REPLAY.read_text(encoding="utf-8"))


def test_scores_current_schema():
    f = _forecast()
    out, rows = score_forecast(f, 2025, 10, "stacker-v2")
    assert out["n_games_eligible"] > 5 and rows is not None and rows.height > 200
    assert out["conditional_mae"]["stack_cond"] < out["conditional_mae"]["ecr_cond"] + 0.5      # sanity, not a claim
    assert 0.6 < out["coverage_90"] <= 1.0


def test_scores_legacy_v1_schema():
    f = _forecast()
    for p in f["players"]:
        for k in ("band", "p_active_rate", "expected"):
            p.pop(k, None)
    out, rows = score_forecast(f, 2025, 10, "stacker-v1")
    assert rows is not None and "conditional_mae" in out and 0.0 <= out["coverage_90"] <= 1.0


def test_games_before_generation_are_not_credited():
    f = _forecast()
    f["generated_at"] = "2030-01-01T00:00:00+00:00"          # forecast "written" after every game
    out, rows = score_forecast(f, 2025, 10, "stacker-v2")
    assert rows is None and out["n_games_eligible"] == 0
