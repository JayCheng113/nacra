"""Round 11 (C24): a token file other users may read is used, with one WARNING to chmod it 600."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest

from nacra.core import config
from nacra.core.config import file_token

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "_LOOSE_TOKEN_FILES", set(), raising=False)


def _token(tmp_path: Path, mode: int) -> Path:
    path = tmp_path / "token"
    path.write_text("yh_secretvalue\n")
    path.chmod(mode)
    return path


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def test_a_world_readable_token_file_warns_once_and_is_still_used(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _token(tmp_path, 0o644)
    with caplog.at_level(logging.WARNING, logger="nacra.core.config"):
        assert file_token(path).get_secret_value() == "yh_secretvalue"
        assert file_token(path).get_secret_value() == "yh_secretvalue"
    (message,) = _warnings(caplog)
    assert message == (
        f"token file {path} is readable or writable by other users (mode 0644); run `chmod 600 {path}`"
    )
    assert "yh_secretvalue" not in caplog.text


def test_a_private_token_file_does_not_warn(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    for mode in (0o600, 0o400):
        path = _token(tmp_path, mode)
        with caplog.at_level(logging.WARNING, logger="nacra.core.config"):
            file_token(path)
        path.chmod(0o600)
        path.unlink()
    assert _warnings(caplog) == []


def test_a_group_readable_token_file_warns(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    path = _token(tmp_path, 0o640)
    with caplog.at_level(logging.WARNING, logger="nacra.core.config"):
        file_token(path)
    assert ["(mode 0640)" in m for m in _warnings(caplog)] == [True]
