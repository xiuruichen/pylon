"""The immutable game-forecast archive and its scoring rule, on synthetic data (no data directory needed)."""
import json

import pytest

import nflml.game_forecast as gf


def fake_forecast(generated_at: str) -> dict:
    m = {"p_home": 0.7, "mu_margin": 3.0, "sd_margin": 13.0, "mu_total": 44.0, "sd_total": 10.0}
    return {"generated_at": generated_at, "season": 2026, "week": 14, "model_version": "games-v1", "models": ["vegas", "elo"],
            "games": [{"game_id": "g_early", "kickoff_utc": "2026-12-13T18:00:00+00:00", "models": {"vegas": m, "elo": m}},
                      {"game_id": "g_late", "kickoff_utc": "2026-12-13T21:25:00+00:00", "models": {"vegas": m, "elo": m}}]}


def test_archive_refuses_to_overwrite(tmp_path):
    (tmp_path / gf.filename(2026, 14)).write_text("{}")
    with pytest.raises(RuntimeError, match="immutable"):
        gf.assert_not_archived(2026, 14, tmp_path)
    gf.assert_not_archived(2026, 15, tmp_path)   # another week is fine


def test_only_games_that_kick_off_after_the_archive_are_scored(tmp_path, monkeypatch):
    (tmp_path / gf.filename(2026, 14)).write_text(json.dumps(fake_forecast("2026-12-13T19:00:00+00:00")))
    monkeypatch.setattr(gf, "_results", lambda: [{"game_id": "g_early", "home_score": 20, "away_score": 17}, {"game_id": "g_late", "home_score": 24, "away_score": 10}])
    out = gf.score_games(2026, 14, tmp_path)
    assert out["game_ids"] == ["g_late"] and out["n_scored"] == 1     # g_early had kicked off (18:00) before the 19:00 archive
    assert (tmp_path / "scores" / "scores_2026_w14_games-v1.json").exists()
    st = gf.games_status(tmp_path, boot=50)
    assert st["n_games"] == 1 and set(st["models"]) == {"vegas", "elo"}


def test_unplayed_games_are_not_scored(tmp_path, monkeypatch):
    (tmp_path / gf.filename(2026, 14)).write_text(json.dumps(fake_forecast("2026-12-12T12:00:00+00:00")))
    monkeypatch.setattr(gf, "_results", lambda: [{"game_id": "g_early", "home_score": None, "away_score": None}])
    assert gf.score_games(2026, 14, tmp_path)["n_scored"] == 0
