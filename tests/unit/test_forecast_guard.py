import hashlib

import pytest

from nflml import forecast as fc


def test_archived_week_is_refused(tmp_path):
    (tmp_path / "forecast_2026_w13.json").write_text("{}")
    with pytest.raises(RuntimeError, match="immutable"):
        fc.assert_not_archived(2026, 13, tmp_path)
    fc.assert_not_archived(2026, 14, tmp_path)  # a different week is fine


def test_versioned_name_also_blocks(tmp_path):
    (tmp_path / "forecast_2026_w14_stacker-v1.json").write_text("{}")
    with pytest.raises(RuntimeError):
        fc.assert_not_archived(2026, 14, tmp_path)


def test_missing_saved_predictions_fails_loudly(tmp_path):
    missing = tmp_path / "nope.parquet"
    with pytest.raises(FileNotFoundError):
        fc.require_stacker_inputs(missing)
    assert fc.require_stacker_inputs(missing, allow_blend=True) == "blend-fallback"
    present = tmp_path / "ok.parquet"
    present.write_bytes(b"x")
    assert fc.require_stacker_inputs(present) == fc.MODEL_VERSION


def test_archive_records_sha_and_never_overwrites(tmp_path):
    src = tmp_path / "forecast_2026_w14_stacker-v1.json"
    src.write_text('{"a": 1}')
    arch = tmp_path / "archive"
    digest = fc.archive_forecast(src, arch)
    assert digest == hashlib.sha256(b'{"a": 1}').hexdigest()
    assert f"{digest} *{src.name}" in (arch / "SHA256SUMS").read_text()
    with pytest.raises(RuntimeError):
        fc.archive_forecast(src, arch)
