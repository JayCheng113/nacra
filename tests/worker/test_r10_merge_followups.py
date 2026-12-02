"""Round 10 merge follow-ups: the worker escapes the release detail it sends (C13, worker side) and
reads an adapter's infra reason bound from ``core.adapter_rpc.ADAPTER_REASON_MAX`` (C12)."""

from __future__ import annotations

import json
import sys

import pytest

from nacra.adapters.base import AdapterError
from nacra.core.adapter_rpc import ADAPTER_REASON_MAX, RpcErrorCode
from nacra.core.text import escape_bounded
from nacra.worker.loop import RELEASE_DETAIL_MAX, _adapter_failure

from .test_r9_worker import failing, make_worker  # noqa: F401 (a fixture)
from .test_r10_pct_redaction import ADAPTER, _worker

PY = sys.executable


def test_escape_bounded_escapes_and_never_splits_an_escape() -> None:
    assert escape_bounded("a\x1bb\u202ec\nd", 100) == "a\\x1bb\\u202ec\\nd"
    assert escape_bounded("plain", 3) == "pla"
    # 'ab' then ESC (4 characters escaped): a limit of 5 keeps 'ab' only, not 'ab\\x1'
    assert escape_bounded("ab\x1bcd", 5) == "ab"
    assert escape_bounded("ab\x1bcd", 6) == "ab\\x1b"
    assert escape_bounded("x\ny", 10, allow="\n") == "x\ny"


def test_the_worker_sends_a_release_detail_with_terminal_controls_escaped(
    tmp_path, api, builders, bundler, worker_environ
) -> None:
    """The control plane escapes a stored release detail (C13); the worker now sends it escaped as
    well, so an older control plane and the worker's own request log never carry raw ESC, RLO or
    line breaks from an adapter's message."""
    error = {
        "code": -32010,
        "message": "start failed \x1b[2J\u202egnp.exe\nforged line " + "z" * 600,
        "data": {"reason": "env-start"},
    }
    worker = _worker(tmp_path, api, bundler, worker_environ, [PY, "-c", ADAPTER, json.dumps(error)])
    worker.start()
    trial = builders["trial"](kind="raw")
    api.queue.append(builders["assignment"](trial, credentials=[builders["credential_lease"]()]))
    assert worker.run_once().status == "released"
    detail = api.last("release_trial")["detail"]
    assert detail.startswith("start failed \\x1b[2J\\u202egnp.exe\\nforged line z")
    assert not any(ch in detail for ch in "\x1b\u202e\n")
    assert len(detail) <= RELEASE_DETAIL_MAX


@pytest.mark.parametrize(("length", "kept"), [(ADAPTER_REASON_MAX, True), (ADAPTER_REASON_MAX + 1, False)])
def test_an_adapter_errors_reason_is_bounded_by_adapter_reason_max(length: int, kept: bool) -> None:
    reason = "r" * length
    exc = AdapterError(RpcErrorCode.PREPARE_FAILED, "failed", {"reason": reason})
    assert _adapter_failure(exc).reason == (reason if kept else "prepare-failed")


def test_escape_bounded_note_keeps_the_trailing_note_of_a_control_heavy_detail() -> None:
    """Round 10 review: escaping after ``_with_note`` grew each control character 4-6 times, so the
    cut dropped the ``logs withheld: ... canary:`` note the control plane withholds on (C01) and
    brief counts (C10)."""
    from nacra.control.service import CANARY_DETAIL_WITHHELD, release_note
    from nacra.core.bundle import RELEASE_NOTE_MARKERS, SCRUB_WITHHELD_NOTE
    from nacra.core.text import escape_bounded_note
    from nacra.worker.loop import _with_note

    note = f"{SCRUB_WITHHELD_NOTE}canary:key:pct"
    raw = _with_note("adapter said: " + "\x1b" * 300 + "x" * 300, note)
    assert raw.endswith(note)  # the raw text keeps it
    sent = escape_bounded_note(raw, RELEASE_DETAIL_MAX, RELEASE_NOTE_MARKERS)
    assert len(sent) <= RELEASE_DETAIL_MAX and sent.endswith(f"; {note}")
    assert sent.startswith("adapter said: \\x1b") and "\x1b" not in sent
    # the control plane withholds the adapter's text, whether a new worker escaped it or an older
    # one sent it raw
    assert release_note(sent) == f"{CANARY_DETAIL_WITHHELD}; {note}"
    assert release_note(raw) == f"{CANARY_DETAIL_WITHHELD}; {note}"
    # without a canary rule the stored detail still ends with the note (brief counts it)
    plain = _with_note("\x1b" * 400, "logs not kept: unavailable")
    assert release_note(plain).endswith("; logs not kept: unavailable")
    # a short text is escaped whole; a text without a note is cut like escape_bounded
    short = escape_bounded_note("a\x1b; logs not kept: x", 100, RELEASE_NOTE_MARKERS)
    assert short == "a\\x1b; logs not kept: x"
    assert escape_bounded_note("\x1b" * 200, 10, RELEASE_NOTE_MARKERS) == escape_bounded("\x1b" * 200, 10)


def test_the_worker_keeps_the_withheld_note_after_an_ansi_coloured_adapter_error(
    api,
    builders,
    make_worker,  # noqa: F811 (the fixture imported above)
) -> None:
    error = {
        "code": -32010,
        "message": "\x1b[31mserver did not start\x1b[0m " * 40,
        "data": {"reason": "env-start"},
    }
    worker = make_worker(failing("sk-test-FAKE-leaked-0123456789", error))
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    assert worker.run_once().status == "released"
    detail = api.last("release_trial")["detail"]
    assert len(detail) <= RELEASE_DETAIL_MAX and "\x1b" not in detail
    assert detail.startswith("\\x1b[31mserver did not start")
    assert detail.endswith("; logs withheld: the scrubber found regex:fake-token")
