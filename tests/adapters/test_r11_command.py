"""Round 11 command adapter fixes: result.json parse classes (C15) and a dropped trajectory_format
tag (C17)."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest

from nacra.adapters.command import CommandAdapter
from nacra.core.adapter_rpc import ClassifyParams, CollectParams
from nacra.core.models import ClassKind, OutcomeStatus

from .test_command import _adapter, _full_run, _script


def _collect_only(tmp_path: Path, out: Path, **kw) -> tuple:
    adapter = CommandAdapter(log_dir=tmp_path / "adapter", base_env={}, **kw)
    collected = adapter.collect(CollectParams(output_dir=str(out)))
    cls = adapter.classify(ClassifyParams(outcome=collected.outcome, exit_code=None, stderr_tail=""))
    return collected, cls


GOOD = json.dumps({"passed": True, "reward": 1.0})


@pytest.mark.parametrize(
    ("raw", "says"),
    [
        (GOOD.encode("utf-16"), "not UTF-8 text"),
        (b"\xff" + GOOD.encode(), "not UTF-8 text"),
        (b"\xef\xbb\xbf" + GOOD.encode(), "Unexpected UTF-8 BOM"),
        (("[" * 200 + "]" * 200).encode(), "nested too deeply"),
        (('{"reward": ' + "7" * 5000 + "}").encode(), "integer longer than Python reads"),
    ],
    ids=["utf-16", "latin-1", "utf-8-bom", "nested", "long-int"],
)
def test_a_result_json_no_rerun_would_fix_is_not_retried(tmp_path: Path, raw: bytes, says: str) -> None:
    """Round 11 (C15): these were retryable infra/no-result, so the same program ran again to the
    same unreadable file until max_attempts."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "result.json").write_bytes(raw)
    collected, cls = _collect_only(tmp_path, out)
    assert collected.outcome.status is OutcomeStatus.ERROR
    assert collected.outcome.error.startswith("result.json invalid: ") and says in collected.outcome.error
    assert (cls.kind, cls.reason, cls.retryable) == (ClassKind.INFRA, "invalid-outcome", False)


@pytest.mark.parametrize(
    ("raw", "says"),
    [
        (b"", "empty"),
        (b"  \n", "empty"),
        (GOOD.encode()[:-5], "not JSON"),
        (b'{"error": "caf\xc3', "not UTF-8 text"),  # a multi-byte character cut at the end
        (b'{"a" 1}', "not JSON"),
    ],
    ids=["empty", "blank", "truncated", "cut-character", "syntax"],
)
def test_an_empty_or_cut_short_result_json_stays_retryable(tmp_path: Path, raw: bytes, says: str) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "result.json").write_bytes(raw)
    collected, cls = _collect_only(tmp_path, out)
    assert says in collected.outcome.error
    assert (cls.kind, cls.reason, cls.retryable) == (ClassKind.INFRA, "no-result", True)


# ----------------------------------------------------------------------------------------- C17
def test_an_arms_trajectory_tag_without_a_trajectory_is_dropped_with_a_warning(
    tmp_path: Path, base_env, make_trial, make_params, caplog
) -> None:
    """Round 11 (C17): the tag was dropped silently (the worker warns for an RPC adapter's)."""
    prog = _script(
        tmp_path,
        "import json, os, pathlib\n"
        "out = pathlib.Path(os.environ['NACRA_OUTPUT_DIR'])\n"
        "(out / 'result.json').write_text(json.dumps({'reward': 1.0, 'passed': True}))\n",
    )
    options = {"trajectory_format": "openai-messages", "trajectory_format_version": "1"}
    trial = make_trial(command=[sys.executable, prog], options=options)
    with caplog.at_level(logging.WARNING, logger="nacra.adapters.command"):
        _, collected, _ = _full_run(_adapter(tmp_path, base_env), make_params(trial))
    assert collected.trajectory is None and collected.trajectory_format is None
    assert f"trial {trial.id}: the adapter's trajectory_format tag openai-messages/1 was dropped" in (
        caplog.text
    )
    assert "wrote no trajectory.json" in caplog.text
