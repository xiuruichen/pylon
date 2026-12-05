import hashlib

import pytest

from nflml import forecast as fc


def test_archived_model_week_is_refused_but_other_models_do_not_block(tmp_path):
    (tmp_path / "forecast_2026_w13.json").write_text("{}")            # legacy v1 record (no model suffix)
    fc.assert_not_archived(2026, 13, tmp_path)                           # does not block the v2 forecast
    (tmp_path / fc.forecast_filename(2026, 13)).write_text("{}")
    with pytest.raises(RuntimeError, match="immutable"):
        fc.assert_not_archived(2026, 13, tmp_path)
    fc.assert_not_archived(2026, 14, tmp_path)                           # a different week is fine
    fc.assert_not_archived(2026, 13, tmp_path, model="stacker-v3")        # a different model is fine


def test_missing_training_table_fails_loudly(tmp_path):
    missing = tmp_path / "nope.parquet"
    with pytest.raises(FileNotFoundError):
        fc.require_stacker_inputs(missing)
    assert fc.require_stacker_inputs(missing, allow_blend=True) == "blend-fallback"
    present = tmp_path / "ok.parquet"
    present.write_bytes(b"x")
    assert fc.require_stacker_inputs(present) == fc.MODEL_VERSION


def test_archive_records_sha_and_never_overwrites(tmp_path):
    src = tmp_path / fc.forecast_filename(2026, 14)
    src.write_text('{"a": 1}')
    arch = tmp_path / "archive"
    digest = fc.archive_forecast(src, arch)
    assert digest == hashlib.sha256(b'{"a": 1}').hexdigest()
    assert f"{digest} *{src.name}" in (arch / "SHA256SUMS").read_text()
    with pytest.raises(RuntimeError):
        fc.archive_forecast(src, arch)
