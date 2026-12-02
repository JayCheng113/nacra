"""Logging of failed catalog writes: a disk error is an outage, logged quietly (round 8, C19)."""

from __future__ import annotations

import errno
import logging

import pytest
from control_fakes import Env, spec

from nacra.control import plane as plane_module


def _queue_two(env: Env, monkeypatch: pytest.MonkeyPatch, error: BaseException) -> None:
    """Two trials whose catalog writes fail with ``error`` (each apply queues and flushes a row)."""

    def fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(env.catalog, "ingest", fail)
    env.task("t1")
    env.apply(spec("one", k=1))
    env.apply(spec("two", k=1))


def _catalog_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if "catalog write" in r.getMessage()]


def test_a_disk_error_in_a_catalog_write_logs_one_warning_without_a_traceback(
    env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = [100.0]
    env.plane.monotonic = lambda: clock[0]  # type: ignore[method-assign]
    caplog.set_level(logging.WARNING, logger="nacra.control")
    too_large = OSError(errno.EFBIG, "Error writing bytes to file. Detail: [errno 27] File too large")
    _queue_two(env, monkeypatch, too_large)
    (record,) = _catalog_records(caplog)
    assert record.levelno == logging.WARNING and record.exc_info is None
    assert "EFBIG" in record.getMessage() and "stay queued" in record.getMessage()
    assert env.plane.catalog_backlog() == 2
    clock[0] += plane_module.CATALOG_DISK_LOG_S
    caplog.clear()
    env.plane.flush_catalog()  # the next warning after the quiet time counts the ones not logged
    (record,) = _catalog_records(caplog)
    assert "more such failure(s) not logged" in record.getMessage()


def test_a_disk_error_raised_from_another_error_is_one_too() -> None:
    try:
        try:
            raise OSError(errno.ENOSPC, "No space left on device")
        except OSError as inner:
            raise RuntimeError("parquet writer failed") from inner
    except RuntimeError as outer:
        found = plane_module.catalog_disk_error(outer)
    assert found is not None and found.errno == errno.ENOSPC
    assert plane_module.catalog_disk_error(OSError("catalog volume unavailable")) is None


def test_any_other_catalog_write_failure_still_logs_its_traceback(
    env: Env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.WARNING, logger="nacra.control")
    _queue_two(env, monkeypatch, ValueError("bad row"))
    records = _catalog_records(caplog)
    assert len(records) == 2
    assert all(r.levelno == logging.ERROR and r.exc_info is not None for r in records)
