import json

from nflml import webexport


def _forecast(week: int, version: str | None, replay: bool = False) -> dict:
    d = {"season": 2026, "week": week, "players": [{"id": "a", "name": "A"}], "generated_at": "2026-12-01T00:00:00+00:00"}
    if version:
        d["model_version"] = version
    if replay:
        d["replay"] = True
    return d


def test_export_copies_versioned_forecasts_only_and_writes_index(tmp_path, monkeypatch):
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    (src / "forecast_2026_w13.json").write_text(json.dumps(_forecast(13, None)), encoding="utf-8")        # v1: no model_version, skipped
    (src / "forecast_2026_w13_stacker-v2.json").write_text(json.dumps(_forecast(13, "stacker-v2")), encoding="utf-8")
    (src / "forecast_2025_w10_stacker-v2_replay.json").write_text(json.dumps(_forecast(10, "stacker-v2", True)), encoding="utf-8")
    (src / "decisions.json").write_text(json.dumps({"actions": ["go"]}), encoding="utf-8")
    (src / "drives_2026_w13_stacker-v2.json").write_text(json.dumps({"season": 2026, "week": 13, "model_version": "stacker-v2"}), encoding="utf-8")
    monkeypatch.setattr(webexport, "SRC", src)
    monkeypatch.setattr(webexport, "OUT", out)
    index = webexport.export_web()
    files = [f["file"] for f in index["forecasts"]]
    assert files == ["forecasts/forecast_2026_w13_stacker-v2.json", "forecasts/forecast_2025_w10_stacker-v2_replay.json"]  # live first, replay last
    assert not (out / "forecasts" / "forecast_2026_w13.json").exists()
    assert json.loads((out / "drives.json").read_text(encoding="utf-8")).keys() == {"2026-13-stacker-v2"}
    assert (out / "decisions.json").exists() and "decisions" in index["has"] and "drives" in index["has"]
    for item in index["forecasts"]:   # the index hash is the hash of the copied bytes
        import hashlib
        assert item["sha256"] == hashlib.sha256((out / item["file"]).read_bytes()).hexdigest()
