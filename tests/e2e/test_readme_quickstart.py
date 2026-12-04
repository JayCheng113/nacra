"""The README quick start, run as written on a machine without a container runtime or a model account:
the example campaign completes and its trials get GENUINE verdicts."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from e2e_support import free_port

pytestmark = [pytest.mark.e2e, pytest.mark.slow]

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(sys.executable).parent
TERMINAL = {"committed", "cancelled", "failed", "quarantined"}


def quick_start_block() -> str:
    """The ``bash`` block of the README's Quickstart section that runs Nacra (the one after the
    install block: it starts with ``nacra init``)."""
    section = ROOT.joinpath("README.md").read_text(encoding="utf-8").split("## Quickstart", 1)[1]
    section = section.split("\n## ", 1)[0]
    blocks = [b.split("\n```", 1)[0] for b in section.split("```bash\n")[1:]]
    (block,) = [b for b in blocks if "\nnacra init " in "\n" + b]
    return block


def _script(block: str) -> str:
    """The block (the test runs this checkout's ``nacra``), with the PID of every background
    process recorded so the test stops exactly those."""
    lines = block.splitlines()
    assert not any(line.startswith(("uv tool install", "pip install")) for line in lines)
    out = ["set -euo pipefail"]
    for line in lines:
        command = line.split(" #", 1)[0].rstrip()
        if command.endswith("&"):
            line = f'{command} echo $! >> "$QS_PIDS"'
        out.append(line)
    return "\n".join(out) + "\n"


def _env(tmp_path: Path, port: int) -> dict[str, str]:
    """A fresh user: HOME (so ~/.nacra is a new home), a PATH with this checkout's nacra, git and a
    `python3`, and nothing that looks like a container runtime or an account."""
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "python3").symlink_to(sys.executable)
    for name in ("git", "cat", "bash"):
        found = shutil.which(name)
        assert found, f"{name} is needed on PATH"
        (tools / name).symlink_to(found)
    home = tmp_path / "home"
    home.mkdir()
    return {
        "PATH": f"{tools}:{BIN}",
        "HOME": str(home),
        "LANG": "C.UTF-8",
        "NACRA_PORT": str(port),  # the README's 7733 may be in use on a shared machine
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "QS_PIDS": str(tmp_path / "pids"),
    }


def _nacra(env: dict[str, str], cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(BIN / "nacra"), *args], env=env, cwd=cwd, capture_output=True, text=True, timeout=60
    )


def _stop(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
    deadline = time.monotonic() + 30
    for pid in pids:
        while time.monotonic() < deadline:
            try:
                finished, _ = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:  # not our child (started by the script's shell)
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.1)
                continue
            if finished:
                break
            time.sleep(0.1)
        else:  # pragma: no cover - a hung process
            os.kill(pid, signal.SIGKILL)


def test_readme_quick_start_runs_as_written(tmp_path: Path) -> None:
    env = _env(tmp_path, free_port())
    work = tmp_path / "work"
    work.mkdir()
    log = tmp_path / "quick-start.log"
    pids: list[int] = []
    try:
        with log.open("w") as out:
            done = subprocess.run(
                ["bash", "-c", _script(quick_start_block())],
                env=env,
                cwd=work,
                stdout=out,
                stderr=subprocess.STDOUT,
                timeout=240,
                check=False,
            )
        pid_file = Path(env["QS_PIDS"])
        pids = [int(p) for p in pid_file.read_text().split()] if pid_file.exists() else []
        assert done.returncode == 0, log.read_text()
        assert len(pids) == 2  # nacra serve and nacra worker

        def trials() -> list[dict[str, Any]]:
            listed = _nacra(env, work, "trials", "list", "--campaign", "example", "--json")
            assert listed.returncode == 0, listed.stderr
            page = json.loads(listed.stdout)
            assert page["truncated"] is False  # one page holds the quick start's trials
            return page["trials"]

        deadline = time.monotonic() + 180
        current = trials()
        while time.monotonic() < deadline and not (current and {t["state"] for t in current} <= TERMINAL):
            time.sleep(1)
            current = trials()
        states = {t["state"] for t in current}
        assert current and states <= TERMINAL, (states, log.read_text())
        committed = [t for t in current if t["state"] == "committed"]
        assert committed and states <= {"committed", "cancelled"}
        assert {t["verdict"] for t in committed} == {"GENUINE_PASS"}  # ratified by confirm_completed
        assert all(t["reward"] == 1.0 for t in committed)
        assert {t["spec"]["arm"] for t in committed} == {"model-a", "model-b"}

        # the README's own query, once everything settled: stop_when-cancelled trials keep verdict
        # PENDING, and the documented query leaves them out
        (line,) = [x for x in quick_start_block().splitlines() if x.startswith("nacra query ")]
        query = shlex.split(line)[2]
        assert "state != 'cancelled'" in query
        rows = _nacra(env, work, "query", query)
        assert rows.returncode == 0, rows.stderr
        assert "GENUINE_PASS" in rows.stdout and "PENDING" not in rows.stdout, rows.stdout
        home = Path(env["HOME"]) / ".nacra"
        assert (home / "nacra.db").stat().st_mode & 0o077 == 0
    finally:
        _stop(pids)
