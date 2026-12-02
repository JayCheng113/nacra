from __future__ import annotations

import io
import json
import re
import sys
import threading
import time
from pathlib import Path

import pytest

from nacra.adapters.base import AdapterError
from nacra.adapters.rpc import AdapterServer, CallOrder, RpcTimeouts, SubprocessAdapter
from nacra.core.adapter_rpc import ClassifyParams, CollectParams, ProgressParams, RpcErrorCode, RunParams
from nacra.core.models import ClassKind, OutcomeStatus, TrialPhase


def _client(tmp_path: Path, argv: list[str], env: dict, progress: list | None = None) -> SubprocessAdapter:
    return SubprocessAdapter(
        argv,
        env=env,
        cwd=tmp_path / "scratch",
        log_dir=tmp_path / "spool" / "adapter",
        on_progress=(progress.append if progress is not None else None),
        timeouts=RpcTimeouts(describe=20, prepare=20, run_grace=20, collect=20, classify=20, shutdown=10),
        cancel_grace_s=5,
    )


def test_full_session_over_stdio(tmp_path, make_trial, make_params, toy_adapter_argv, base_env):
    progress: list[ProgressParams] = []
    trial = make_trial(kind="toy")
    client = _client(tmp_path, toy_adapter_argv, {**base_env, "TOY_KEY": "sk-test-FAKE-rpc-000001"}, progress)
    try:
        desc = client.describe()
        assert desc.name == "toy" and desc.protocol == "nacra-adapter/1"
        prep = client.prepare(make_params(trial))
        assert prep.notes == ["TOY_KEY set: yes"]
        run = client.run(RunParams(timeout_s=10))
        assert run.exit_code == 0
        collected = client.collect(CollectParams(output_dir=str(tmp_path / "spool" / "output")))
        assert collected.outcome.status is OutcomeStatus.COMPLETED and collected.outcome.reward == 1.0
        cls = client.classify(ClassifyParams(outcome=collected.outcome))
        assert cls.kind is ClassKind.OK
    finally:
        client.close()
    assert not client.process.alive()
    assert [p.phase for p in progress] == [TrialPhase.RUNNING]
    transcript = [json.loads(line) for line in client.transcript_path.read_text().splitlines()]
    methods = [e["msg"].get("method") for e in transcript if e["dir"] == "send"]
    assert methods == ["describe", "prepare", "run", "collect", "classify", "shutdown"]
    assert "sk-test-FAKE-rpc-000001" not in client.transcript_path.read_text()
    assert "toy adapter prepared" in client.stderr_path.read_text()


def test_prepare_error_code_is_preserved(tmp_path, make_trial, make_params, toy_adapter_argv, base_env):
    client = _client(tmp_path, toy_adapter_argv, base_env)
    try:
        client.describe()
        with pytest.raises(AdapterError) as exc:
            client.prepare(make_params(make_trial(kind="toy", options={"mode": "prepare_fail"})))
        assert exc.value.code == RpcErrorCode.PREPARE_FAILED
        assert "cannot build" in exc.value.message
    finally:
        client.close()


def test_calls_out_of_order_are_refused(tmp_path, make_trial, make_params, toy_adapter_argv, base_env):
    client = _client(tmp_path, toy_adapter_argv, base_env)
    try:
        client.prepare(make_params(make_trial(kind="toy")))
        with pytest.raises(AdapterError) as exc:
            client.describe()
        assert exc.value.code == RpcErrorCode.INVALID_REQUEST
        with pytest.raises(AdapterError):
            client.prepare(make_params(make_trial(kind="toy")))
    finally:
        client.close()


def test_cancel_during_run(tmp_path, make_trial, make_params, toy_adapter_argv, base_env):
    client = _client(tmp_path, toy_adapter_argv, base_env)
    try:
        client.prepare(make_params(make_trial(kind="toy", options={"mode": "sleep"})))
        threading.Timer(0.5, client.cancel).start()
        t0 = time.monotonic()
        run = client.run(RunParams(timeout_s=30))
        assert run.cancelled
        assert time.monotonic() - t0 < 10
    finally:
        client.close()


def test_adapter_dying_mid_call_fails_the_call(tmp_path, make_trial, make_params, toy_adapter_argv, base_env):
    client = _client(tmp_path, toy_adapter_argv, base_env)
    try:
        client.prepare(make_params(make_trial(kind="toy", options={"mode": "exit_in_run"})))
        with pytest.raises(AdapterError) as exc:
            client.run(RunParams(timeout_s=30))
        assert exc.value.code == RpcErrorCode.INTERNAL_ERROR
        assert "exited" in exc.value.message
    finally:
        client.close()


def test_missing_program_is_a_prepare_failure(tmp_path, base_env):
    with pytest.raises(AdapterError) as exc:
        _client(tmp_path, ["/nonexistent/adapter-program"], base_env)
    assert exc.value.code == RpcErrorCode.PREPARE_FAILED


def test_call_order_rules():
    order = CallOrder()
    order.check("describe")
    order.check("run")  # skipping ahead is allowed
    with pytest.raises(AdapterError):
        order.check("prepare")  # never backwards
    with pytest.raises(AdapterError):
        order.check("run")  # at most once
    order.check("shutdown")
    with pytest.raises(AdapterError) as exc:
        CallOrder().check("exec")
    assert exc.value.code == RpcErrorCode.METHOD_NOT_FOUND


class _Echo:
    def __init__(self) -> None:
        self.cancelled = False
        self.closed = False

    def describe(self):
        from nacra.core.adapter_rpc import AdapterDescription

        return AdapterDescription(name="echo", version="1")

    def cancel(self):
        self.cancelled = True

    def close(self):
        self.closed = True


def _serve(lines: list[str]) -> tuple[list[dict], _Echo]:
    stdin = io.BytesIO("".join(line + "\n" for line in lines).encode())
    stdout = io.BytesIO()
    adapter = _Echo()
    AdapterServer(stdin, stdout).serve(adapter)  # type: ignore[arg-type]
    return [json.loads(line) for line in stdout.getvalue().decode().splitlines()], adapter


def test_server_handles_errors_and_notifications():
    out, adapter = _serve(
        [
            "not json",
            json.dumps({"jsonrpc": "2.0", "method": "cancel", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "describe"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "nope"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "run", "params": {"timeout_s": -1}}),
            json.dumps({"jsonrpc": "1.0", "id": 4, "method": "describe"}),
            json.dumps({"jsonrpc": "2.0", "id": 5, "method": "shutdown"}),
            json.dumps({"jsonrpc": "2.0", "id": 6, "method": "describe"}),
        ]
    )
    assert out[0]["error"]["code"] == RpcErrorCode.PARSE_ERROR
    assert out[1]["id"] == 1 and out[1]["result"]["name"] == "echo"
    assert out[2]["error"]["code"] == RpcErrorCode.METHOD_NOT_FOUND
    assert out[3]["error"]["code"] == RpcErrorCode.INVALID_PARAMS
    assert out[4]["error"]["code"] == RpcErrorCode.INVALID_REQUEST
    assert out[5] == {"jsonrpc": "2.0", "id": 5, "result": None}
    assert len(out) == 6  # nothing is served after shutdown
    assert adapter.cancelled and adapter.closed


# ------------------------------------------------------------- protocol strictness and size caps

# An adapter program that answers each call with a canned result (``{"__big__": n}``: a line of
# about n bytes), to exercise what the worker does with answers that break the protocol.
RAW_ADAPTER = """\
import json, sys
answers = json.loads(sys.argv[1])
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    method = msg["method"]
    answer = answers.get(method)
    if isinstance(answer, dict) and "__stderr__" in answer:  # n bytes of log noise on stderr
        n = answer.pop("__stderr__")
        sys.stderr.write("ERR-HEAD " + "e" * n + " ERR-TAIL")
        sys.stderr.flush()
    if isinstance(answer, dict) and "__before__" in answer:  # raw lines sent ahead of the answer
        for raw in answer.pop("__before__"):  # {"deep": n}: a line nested n levels deep
            raw = "[" * raw["deep"] + "]" * raw["deep"] if isinstance(raw, dict) else raw
            sys.stdout.write(raw + "\\n")
    if isinstance(answer, dict) and "__flood__" in answer:  # n progress notifications first
        for i in range(answer.pop("__flood__")):
            note = {"jsonrpc": "2.0", "method": "progress", "params": {"message": f"step {i}"}}
            sys.stdout.write(json.dumps(note) + "\\n")
    if isinstance(answer, dict) and "__error__" in answer:
        error = {"jsonrpc": "2.0", "id": msg["id"], "error": answer["__error__"]}
        sys.stdout.write(json.dumps(error) + "\\n")
    elif isinstance(answer, dict) and "__big__" in answer:
        head = '{"jsonrpc":"2.0","id":%d,"result":{"pad":"' % msg["id"]
        sys.stdout.write(head + "x" * answer["__big__"] + '"}}\\n')
    else:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": answer}) + "\\n")
    sys.stdout.flush()
    if method == "shutdown":
        break
"""

DESCRIBE = {"protocol": "nacra-adapter/1", "name": "raw", "version": "1"}


def _raw(tmp_path: Path, base_env: dict, answers: dict, **kw) -> SubprocessAdapter:
    return SubprocessAdapter(
        [sys.executable, "-c", RAW_ADAPTER, json.dumps(answers)],
        env=base_env,
        cwd=tmp_path / "scratch",
        log_dir=tmp_path / "spool" / "adapter",
        timeouts=RpcTimeouts(describe=20, prepare=20, run_grace=20, collect=20, classify=20, shutdown=10),
        cancel_grace_s=5,
        **kw,
    )


@pytest.mark.parametrize("protocol", ["nacra-adapter/2", None])
def test_describe_with_protocol_2_is_unsupported(tmp_path, base_env, protocol):
    adapter = _raw(tmp_path, base_env, {"describe": {**DESCRIBE, "protocol": protocol, "new": 1}})
    try:
        with pytest.raises(AdapterError) as exc:
            adapter.describe()
        assert exc.value.code == RpcErrorCode.UNSUPPORTED and repr(protocol) in exc.value.message
    finally:
        adapter.close()


def test_describe_without_protocol_defaults_to_v1(tmp_path, base_env):
    answer = {k: v for k, v in DESCRIBE.items() if k != "protocol"}
    adapter = _raw(tmp_path, base_env, {"describe": answer})
    try:
        assert adapter.describe().protocol == "nacra-adapter/1"
    finally:
        adapter.close()


def test_a_deeply_nested_line_is_skipped(tmp_path, base_env, make_trial, make_params):
    """A line json cannot parse for its depth (RecursionError) never ends the reader: the valid
    answer after it is still read, at once. An error object with a non-integer code is an
    internal error, not a dead reader."""
    adapter = _raw(
        tmp_path,
        base_env,
        {
            "describe": {**DESCRIBE, "__before__": [{"deep": 200_000}, "[1, 2"]},
            "prepare": {"__error__": {"code": "not-a-number", "message": "boom"}},
        },
    )
    try:
        started = time.monotonic()
        assert adapter.describe().name == "raw"
        assert time.monotonic() - started < 10  # not the call's timeout
        with pytest.raises(AdapterError) as exc:
            adapter.prepare(make_params(make_trial(kind="raw")))
        assert exc.value.code == RpcErrorCode.INTERNAL_ERROR and exc.value.message == "boom"
        assert adapter._reader.is_alive()
    finally:
        adapter.close()
    transcript = (tmp_path / "spool" / "adapter" / "rpc.jsonl").read_text()
    assert '"raw":"[[[[' in transcript  # the deep line is recorded as a truncated raw head


@pytest.mark.parametrize(
    ("method", "answer", "field"),
    [
        ("describe", {**DESCRIBE, "colour": "blue"}, "colour"),  # unknown keys are errors
        ("describe", {"protocol": "nacra-adapter/1", "version": "1"}, "name"),  # required
    ],
)
def test_a_describe_result_that_breaks_the_protocol_is_invalid_result(
    tmp_path, base_env, method, answer, field
):
    adapter = _raw(tmp_path, base_env, {method: answer})
    try:
        with pytest.raises(AdapterError) as exc:
            adapter.describe()
        assert exc.value.code == RpcErrorCode.INVALID_RESULT and field in exc.value.message
    finally:
        adapter.close()


@pytest.mark.parametrize(
    "answer",
    [
        {"kind": "ok", "reason": "should not be here"},
        {"kind": "ok", "retryable": True},
        {"kind": "infra"},  # infra and void need one
        {"kind": "void", "reason": "\u200b\u200b"},  # R6-T7: an invisible one is blank
    ],
)
def test_a_classification_that_breaks_the_protocol_is_invalid_result(
    tmp_path, base_env, make_trial, make_params, answer
):
    """``ok`` carries no reason, retry or cooldown; other kinds need a reason (-32013)."""
    run = {"exit_code": 0, "duration_s": 1.0}
    collect = {"outcome": {"status": "completed", "reward": 1.0, "passed": True}}
    adapter = _raw(
        tmp_path,
        base_env,
        {"describe": DESCRIBE, "prepare": {}, "run": run, "collect": collect, "classify": answer},
    )
    try:
        adapter.describe()
        adapter.prepare(make_params(make_trial(kind="raw")))
        adapter.run(RunParams(timeout_s=10))
        outcome = adapter.collect(CollectParams(output_dir=str(tmp_path / "out"))).outcome
        with pytest.raises(AdapterError) as exc:
            adapter.classify(ClassifyParams(outcome=outcome))
        assert exc.value.code == RpcErrorCode.INVALID_RESULT
    finally:
        adapter.close()


def _classify_error(tmp_path, base_env, make_trial, make_params, answer) -> AdapterError:
    run = {"exit_code": 0, "duration_s": 1.0}
    collect = {"outcome": {"status": "completed", "reward": 1.0, "passed": True}}
    adapter = _raw(
        tmp_path,
        base_env,
        {"describe": DESCRIBE, "prepare": {}, "run": run, "collect": collect, "classify": answer},
    )
    try:
        adapter.describe()
        adapter.prepare(make_params(make_trial(kind="raw")))
        adapter.run(RunParams(timeout_s=10))
        outcome = adapter.collect(CollectParams(output_dir=str(tmp_path / "out"))).outcome
        with pytest.raises(AdapterError) as exc:
            adapter.classify(ClassifyParams(outcome=outcome))
        return exc.value
    finally:
        adapter.close()


def test_a_blank_classify_reason_error_is_one_line_naming_reason(tmp_path, base_env, make_trial, make_params):
    """R7-T8 (round 7, C40): a blank classify reason was refused with 'fields: <root>' and
    pydantic's multi-line text, with an errors.pydantic.dev URL. Each error is one line,
    '<field>: <message>', and a check of the whole model names its field."""
    err = _classify_error(tmp_path, base_env, make_trial, make_params, {"kind": "void", "reason": " \u200b "})
    assert err.code == RpcErrorCode.INVALID_RESULT
    assert err.message == (
        "the adapter's classify result does not match the protocol: "
        "reason: classify reason is blank (empty or invisible characters only)"
    )
    err = _classify_error(
        tmp_path, base_env, make_trial, make_params, {"kind": "infra", "reason": "x", "colour\n\u001b": 1}
    )
    assert "\n" not in err.message and "pydantic" not in err.message and "<root>" not in err.message
    assert err.message.endswith("colour\\n\\x1b: Extra inputs are not permitted")
    err = _classify_error(tmp_path, base_env, make_trial, make_params, {"kind": "ok", "retryable": True})
    assert "retryable/account_cooldown_until: an ok classification cannot be retryable" in err.message


@pytest.mark.parametrize(
    ("answer", "reason"),
    [
        ({"kind": "infra", "reason": "quo\u202eta", "retryable": True}, "adapter-infra"),
        ({"kind": "void", "reason": "v" * 100}, "adapter-void"),
        ({"kind": "void", "reason": "tab\tinside"}, "adapter-void"),
        ({"kind": "infra", "reason": "quota", "retryable": True}, "quota"),
    ],
)
def test_a_classify_reason_with_hidden_characters_or_too_long_falls_back(
    tmp_path, base_env, make_trial, make_params, answer, reason
):
    """R10-T3 (round 10, C12): a classify reason kept inner bidi and control characters and up to
    200 characters; such a reason is now the default ``adapter-<kind>``, as for an error's reason."""
    run = {"exit_code": 0, "duration_s": 1.0}
    collect = {"outcome": {"status": "completed", "reward": 0.0, "passed": False}}
    adapter = _raw(
        tmp_path,
        base_env,
        {"describe": DESCRIBE, "prepare": {}, "run": run, "collect": collect, "classify": answer},
    )
    try:
        adapter.describe()
        adapter.prepare(make_params(make_trial(kind="raw")))
        adapter.run(RunParams(timeout_s=10))
        outcome = adapter.collect(CollectParams(output_dir=str(tmp_path / "out"))).outcome
        cls = adapter.classify(ClassifyParams(outcome=outcome))
        assert (cls.kind.value, cls.reason) == (answer["kind"], reason)
        assert cls.retryable is answer.get("retryable", False)
    finally:
        adapter.close()


def test_a_run_result_without_duration_is_invalid_result(tmp_path, base_env, make_trial, make_params):
    adapter = _raw(tmp_path, base_env, {"describe": DESCRIBE, "prepare": {}, "run": {"exit_code": 0}})
    try:
        adapter.describe()
        adapter.prepare(make_params(make_trial(kind="raw")))
        with pytest.raises(AdapterError) as exc:
            adapter.run(RunParams(timeout_s=10))
        assert exc.value.code == RpcErrorCode.INVALID_RESULT and "duration_s" in exc.value.message
    finally:
        adapter.close()


def test_a_message_over_the_limit_fails_the_call_without_holding_it(tmp_path, base_env):
    adapter = _raw(
        tmp_path, base_env, {"describe": {"__big__": 5 * 1024 * 1024}}, max_message_bytes=64 * 1024
    )
    try:
        with pytest.raises(AdapterError) as exc:
            adapter.describe()
        assert (
            exc.value.code == RpcErrorCode.INVALID_RESULT and "over the 65536-byte limit" in exc.value.message
        )
    finally:
        adapter.close()
    transcript = (tmp_path / "spool" / "adapter" / "rpc.jsonl").read_text()
    assert len(transcript) < 64 * 1024 and "was dropped" in transcript


def test_the_transcript_is_capped(tmp_path, base_env, make_trial, make_params):
    """A runaway adapter (a flood of progress notifications) cannot grow ``rpc.jsonl`` past
    ``capture_max_bytes``: its head and tail are kept around an ``omitted`` entry, every line stays
    whole JSON, and the outcome says how much was left out."""
    cap = 64 * 1024
    run = {"exit_code": 0, "duration_s": 1.0, "__flood__": 6000}
    collect = {"outcome": {"status": "completed", "reward": 1.0, "passed": True}}
    adapter = _raw(
        tmp_path,
        base_env,
        {"describe": DESCRIBE, "prepare": {}, "run": run, "collect": collect},
        capture_max_bytes=cap,
    )
    try:
        adapter.describe()
        adapter.prepare(make_params(make_trial(kind="raw")))
        adapter.run(RunParams(timeout_s=30))
        result = adapter.collect(CollectParams(output_dir=str(tmp_path / "out")))
        assert result.outcome.metrics["capture.adapter_rpc_omitted_bytes"] > 0
    finally:
        adapter.close()
    data = (tmp_path / "spool" / "adapter" / "rpc.jsonl").read_bytes()
    assert len(data) <= cap
    entries = [json.loads(line) for line in data.splitlines()]
    assert entries[0]["dir"] == "send" and entries[0]["msg"]["method"] == "describe"  # the head
    assert any(e.get("msg", {}).get("method") == "shutdown" for e in entries[-3:])  # the tail
    (marker,) = [e for e in entries if e["dir"] == "omitted"]
    assert marker["bytes"] > 6000 * 50 - cap and "worker.capture_max_bytes" in marker["note"]


def test_adapter_stderr_beyond_the_cap_keeps_head_and_tail(tmp_path, base_env, make_trial, make_params):
    cap = 64 * 1024
    # 300 KB through a 64 KiB pipe: by the time run answers, the pump has dropped part of it
    run = {"exit_code": 0, "duration_s": 1.0, "__stderr__": 300000}
    collect = {"outcome": {"status": "completed", "reward": 1.0, "passed": True}}
    adapter = _raw(
        tmp_path,
        base_env,
        {"describe": DESCRIBE, "prepare": {}, "run": run, "collect": collect},
        capture_max_bytes=cap,
    )
    try:
        adapter.describe()
        adapter.prepare(make_params(make_trial(kind="raw")))
        adapter.run(RunParams(timeout_s=10))
        result = adapter.collect(CollectParams(output_dir=str(tmp_path / "out")))
        assert result.outcome.metrics["capture.adapter_stderr_omitted_bytes"] > 0
    finally:
        adapter.close()
    data = (tmp_path / "spool" / "adapter" / "stderr.log").read_bytes()
    text = data.decode()
    assert text.startswith("ERR-HEAD") and text.endswith("ERR-TAIL") and len(data) <= cap
    marker = re.search(r"\n\[nacra: (\d+) bytes of adapter stderr omitted here[^\]]*\]\n", text)
    assert marker is not None  # the file holds all but what the marker names, marker included
    assert int(marker.group(1)) == 300000 + len("ERR-HEAD  ERR-TAIL") - (len(data) - len(marker.group(0)))


# ------------------------------------------------------------------ teardown (env-services P0)


def _close_timed(client: SubprocessAdapter) -> float:
    client.describe()
    t0 = time.monotonic()
    client.close()
    return time.monotonic() - t0


def test_close_is_fast_and_clean(tmp_path, toy_adapter_argv, base_env):
    """The worker closes stdin right after ``shutdown`` and ``serve_stdio`` ends with a flushed
    ``os._exit``: no second spent in the program's interpreter exit, no fatal error, exit 0 and the
    adapter's last log line (written in ``close()``) kept."""
    client = _client(tmp_path, toy_adapter_argv, base_env)
    elapsed = _close_timed(client)
    assert elapsed < 0.5, elapsed
    assert client.process.popen.returncode == 0
    stderr = client.stderr_path.read_text()
    assert "Fatal Python error" not in stderr
    assert stderr.rstrip().endswith("toy adapter closed")


def test_close_is_fast_for_an_old_style_adapter(tmp_path, toy_adapter_argv, base_env):
    """An adapter that exits normally (its reader thread blocked in a read of stdin, as with
    older libraries) also ends at once: the worker's end of input wakes the reader."""
    client = _client(tmp_path, toy_adapter_argv, {**base_env, "TOY_OLD_EXIT": "1"})
    elapsed = _close_timed(client)
    assert elapsed < 0.5, elapsed
    assert client.process.popen.returncode == 0
    assert "Fatal Python error" not in client.stderr_path.read_text()


def test_end_of_input_after_shutdown_does_not_cancel():
    """The worker's end of input right after ``shutdown`` is not "the worker went away"."""

    class Probe:
        cancelled = 0

        def cancel(self) -> None:
            Probe.cancelled += 1

        def close(self) -> None:
            pass

    request = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "shutdown"}) + "\n"
    out = io.BytesIO()
    server = AdapterServer(io.BytesIO(request.encode()), out)
    assert server.serve(Probe()) == 0  # type: ignore[arg-type]
    assert Probe.cancelled == 0
    assert json.loads(out.getvalue())["result"] is None


def test_an_adapters_reasons_cannot_claim_a_core_host_local_release(
    tmp_path, make_trial, make_params, toy_adapter_argv, base_env
):
    """Item I2: a reason the control plane gives a meaning (a core host-local one, the worker-only
    prefixes) is rewritten to ``adapter:<reason>``; a refusal the adapter declares host-local
    (``data.host_local: true``) becomes ``host-local:<reason>``."""
    from nacra.worker.loop import _adapter_failure

    seen = {}
    for mode in ("prepare_core_reason", "prepare_host_local"):
        client = _client(tmp_path / mode, toy_adapter_argv, base_env)
        try:
            client.describe()
            with pytest.raises(AdapterError) as err:
                client.prepare(make_params(make_trial(kind="toy", options={"mode": mode})))
        finally:
            client.close()
        seen[mode] = _adapter_failure(err.value)
    core = seen["prepare_core_reason"]
    assert (core.reason, core.retryable) == ("adapter:work-dir-full", True)
    declared = seen["prepare_host_local"]
    assert (declared.reason, declared.retryable) == ("host-local:no-pin", True)


def test_adapter_reason_rewrites_only_reserved_reasons() -> None:
    from nacra.core.adapter_rpc import HOST_LOCAL_RELEASE_REASONS, adapter_reason

    assert adapter_reason("image-pull") == "image-pull"
    assert adapter_reason("worker-fenced") == "adapter:worker-fenced"
    assert adapter_reason("host-local:x") == "adapter:host-local:x"
    assert adapter_reason("service-crashed") == "adapter:service-crashed"
    assert all(adapter_reason(r) == f"adapter:{r}" for r in HOST_LOCAL_RELEASE_REASONS)


def test_an_arms_setup_budget_bounds_prepare(tmp_path, make_trial, make_params, toy_adapter_argv, base_env):
    """Item I3: ``setup_timeout_s`` bounds the adapter's prepare apart from the run's timeout_s; a
    prepare that outlasts it ends as ``infra/setup-timeout`` (retryable)."""
    from nacra.worker.loop import _adapter_failure

    trial = make_trial(kind="toy", options={"mode": "prepare_sleep"})
    trial = trial.model_copy(update={"spec": trial.spec.model_copy(update={"setup_timeout_s": 1})})
    client = _client(tmp_path, toy_adapter_argv, base_env)
    t0 = time.monotonic()
    try:
        client.describe()
        with pytest.raises(AdapterError) as err:
            client.prepare(make_params(trial))
    finally:
        client.close()
    assert time.monotonic() - t0 < 15
    failure = _adapter_failure(err.value)
    assert (failure.reason, failure.retryable) == ("setup-timeout", True)


def test_a_setup_budget_is_part_of_the_arm_hash_only_when_set(make_trial) -> None:
    spec = make_trial(kind="toy").spec
    budgeted = spec.model_copy(update={"setup_timeout_s": 120})
    assert "setup_timeout_s" not in spec.model_dump()
    assert budgeted.arm_hash() != spec.arm_hash() and budgeted.model_dump()["setup_timeout_s"] == 120
