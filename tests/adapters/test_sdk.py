"""The zero-dependency adapter SDK and the protocol's JSON Schemas (approved integration item I7)."""

from __future__ import annotations

import ast
import json
import shutil
import socket
import sys
import time
from pathlib import Path

import pytest

from nacra.adapters.base import AdapterError
from nacra.adapters.rpc import RpcTimeouts, SubprocessAdapter
from nacra.core.adapter_rpc import ClassifyParams, CollectParams, PrepareParams, RunParams
from nacra.core.models import ClassKind, OutcomeStatus
from nacra.sdk import SCHEMA_DIR, SDK_PATH, adapter_schemas
from nacra.worker.loop import _adapter_failure

ROOT = Path(__file__).resolve().parents[2]
ECHO = ROOT / "examples" / "adapters" / "echo_adapter.py"


def test_the_sdk_imports_only_the_standard_library() -> None:
    tree = ast.parse(SDK_PATH.read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            imported.add(node.module.split(".")[0])
    assert imported - {"__future__"} <= set(sys.stdlib_module_names), imported


def test_the_checked_in_schemas_are_the_models() -> None:
    """``nacra/schemas/adapter/*.json`` are generated from the protocol models (run
    ``python -c 'import nacra.sdk as s; s.write_schemas()'`` after changing one)."""
    expected = adapter_schemas()
    on_disk = {p.name: json.loads(p.read_text()) for p in SCHEMA_DIR.glob("*.json")}
    assert on_disk == expected
    assert {"describe.result.json", "prepare.params.json", "collect.result.json"} <= set(on_disk)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _client(tmp_path: Path, argv: list[str]) -> SubprocessAdapter:
    return SubprocessAdapter(
        argv,
        env={"PATH": "/usr/bin:/bin"},
        cwd=tmp_path / "scratch",
        log_dir=tmp_path / "spool" / "adapter",
        timeouts=RpcTimeouts(describe=20, prepare=20, run_grace=20, collect=20, classify=20, shutdown=10),
        cancel_grace_s=5,
    )


@pytest.fixture
def echo_argv(tmp_path: Path) -> list[str]:
    """The example adapter with a copy of the SDK next to it, run without site-packages (``-S -E
    -s``), so neither Nacra nor pydantic is importable."""
    home = tmp_path / "adapter"
    home.mkdir()
    shutil.copy(SDK_PATH, home)
    shutil.copy(ECHO, home)
    return [sys.executable, "-S", "-E", "-s", str(home / "echo_adapter.py")]


def test_an_sdk_adapter_speaks_the_protocol_without_nacra(tmp_path, echo_argv, make_trial) -> None:
    trial = make_trial(kind="echo")
    task = tmp_path / "task"
    task.mkdir()
    (task / "instruction.md").write_text("say this back")
    out = tmp_path / "spool" / "output"
    out.mkdir(parents=True)
    client = _client(tmp_path, echo_argv)
    try:
        desc = client.describe()
        assert desc.name == "echo" and desc.protocol == "nacra-adapter/1" and desc.ports == 1
        params = PrepareParams(
            trial_id=trial.id,
            attempt=1,
            spec=trial.spec,
            task_dir=str(task),
            work_dir=str(tmp_path / "scratch"),
            output_dir=str(out),
            slot=0,
            ports=[_free_port()],
        )
        client.prepare(params)
        assert client.run(RunParams(timeout_s=10)).exit_code == 0
        collected = client.collect(CollectParams(output_dir=str(out)))
        assert collected.outcome.status is OutcomeStatus.COMPLETED and collected.outcome.reward == 1.0
        assert collected.trajectory_format == "openai-messages"
        assert json.loads((out / "trajectory.json").read_text())["steps"][0]["reward"] == 1.0
        assert client.classify(ClassifyParams(outcome=collected.outcome)).kind is ClassKind.OK
        t0 = time.monotonic()
    finally:
        client.close()
    assert time.monotonic() - t0 < 0.5 and client.process.popen.returncode == 0
    stderr = client.stderr_path.read_text()
    assert "Fatal Python error" not in stderr and stderr.rstrip().endswith("echo adapter closed")


def test_an_sdk_adapters_prepare_error_keeps_its_reason(tmp_path, echo_argv, make_trial) -> None:
    trial = make_trial(kind="echo")
    with socket.socket() as busy:  # the port the worker gave is taken: the server cannot start
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        client = _client(tmp_path, echo_argv)
        try:
            client.describe()
            params = PrepareParams(
                trial_id=trial.id,
                attempt=1,
                spec=trial.spec,
                task_dir=str(tmp_path),
                work_dir=str(tmp_path / "scratch"),
                output_dir=str(tmp_path),
                ports=[busy.getsockname()[1]],
            )
            with pytest.raises(AdapterError) as err:
                client.prepare(params)
        finally:
            client.close()
    failure = _adapter_failure(err.value)
    assert (failure.reason, failure.retryable) == ("env-start", True)


def test_a_deeply_nested_line_is_a_parse_error_not_the_end_of_the_reader(tmp_path, echo_argv) -> None:
    """R10-T8 (round 10, C33): the SDK's reader caught only ValueError, so a line nested deeper than
    ``json`` parses (RecursionError) ended the reader thread and the adapter answered nothing more."""
    import subprocess

    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "describe"}),
        "[" * 200_000 + "]" * 200_000,
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "shutdown"}),
    ]
    done = subprocess.run(
        echo_argv,
        input=("\n".join(lines) + "\n").encode(),
        capture_output=True,
        timeout=30,
        check=False,
        cwd=tmp_path,
    )
    answers = [json.loads(line) for line in done.stdout.decode().splitlines() if line.strip()]
    assert [a.get("id") for a in answers] == [1, None, 2], (answers, done.stderr.decode()[-2000:])
    assert answers[1]["error"]["code"] == -32700
    assert "result" in answers[2] and answers[2]["result"] is None
