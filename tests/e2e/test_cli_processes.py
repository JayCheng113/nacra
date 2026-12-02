"""End to end through the real processes: ``nacra init``, ``nacra serve`` (control API and MCP in one
process), ``nacra worker`` over HTTP, and the CLI commands a human uses for a toy campaign."""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from e2e_support import PYTHON, TASK, ToyRepo, free_port

pytestmark = pytest.mark.e2e

BIN = Path(sys.executable).parent
NACRA = str(BIN / "nacra")
INIT = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-06-18",
        "capabilities": {},
        "clientInfo": {"name": "e2e", "version": "0"},
    },
}


def _base_env(tmp_path: Path, home: Path, port: int, path: str) -> dict[str, str]:
    """A minimal environment: no inherited NACRA_* variables, a throwaway HOME."""
    user_home = tmp_path / "user-home"
    user_home.mkdir(exist_ok=True)
    return {
        "PATH": path,
        "HOME": str(user_home),
        "LANG": "C.UTF-8",
        "NACRA_HOME": str(home),
        "NACRA_PORT": str(port),
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
    }


class Cli:
    def __init__(self, env: dict[str, str]) -> None:
        self.env = env

    def run(
        self, *args: str, token: str | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        env = dict(self.env)
        if token is not None:
            env["NACRA_TOKEN"] = token
        done = subprocess.run([NACRA, *args], env=env, capture_output=True, text=True, timeout=120)
        if check and done.returncode != 0:
            raise AssertionError(
                f"nacra {' '.join(args)} -> {done.returncode}\n{done.stdout}\n{done.stderr}"
            )
        return done

    def json(self, *args: str, token: str) -> Any:
        return json.loads(self.run("--json", *args, token=token).stdout)

    def start(
        self, *args: str, token: str | None = None, env: dict[str, str] | None = None
    ) -> subprocess.Popen:
        full = dict(env or self.env)
        if token is not None:
            full["NACRA_TOKEN"] = token
        return subprocess.Popen(
            [NACRA, *args], env=full, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )


def _stop(proc: subprocess.Popen, timeout_s: float = 30) -> tuple[int, str]:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, _ = proc.communicate()
        raise AssertionError(f"process did not stop on SIGTERM:\n{out}") from None
    return proc.returncode, out


def _wait(predicate, timeout_s: float, what: str) -> Any:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {what}")


@pytest.fixture
def served(tmp_path: Path) -> Iterator[tuple[Cli, str, str, Path]]:
    """``nacra init`` + ``nacra serve`` on a fresh home; yields (cli, url, owner token, home)."""
    home, port = tmp_path / "home", free_port()
    git_dir = str(Path(shutil.which("git") or "/usr/bin/git").parent)
    cli = Cli(_base_env(tmp_path, home, port, path=git_dir))
    token_file = tmp_path / "owner.token"
    init = cli.run("init", "--user", "alice", "--token-file", str(token_file))
    token = token_file.read_text().strip()
    assert (token_file.stat().st_mode & 0o777) == 0o600
    assert token not in init.stdout + init.stderr  # written once to the file, never printed
    (home / "config.yaml").write_text(
        # the worker runs command trials only for programs its owner allowed
        yaml.safe_dump({"worker": {"poll_timeout_s": 1, "command_allow": [PYTHON]}, "log_level": "WARNING"})
    )
    server = cli.start("serve", "--no-hookup")
    url = f"http://127.0.0.1:{port}"

    def healthy() -> bool:
        if server.poll() is not None:
            raise AssertionError(f"nacra serve exited:\n{server.communicate()[0]}")
        try:
            return httpx.get(f"{url}/healthz", timeout=1).status_code == 200
        except httpx.HTTPError:
            return False

    try:
        _wait(healthy, 30, "nacra serve")
        yield cli, url, token, home
    finally:
        code, out = _stop(server)
        assert code == 0, out  # a graceful stop on SIGTERM
        assert not (home / "run" / "nacrad.pid").exists()


def test_serve_worker_and_cli(served, toy_repo: ToyRepo, tmp_path: Path) -> None:
    cli, url, owner, home = served

    # control API and MCP are served by the same process; /mcp answers without a redirect
    mcp = httpx.post(
        f"{url}/mcp",
        json=INIT,
        headers={
            "Authorization": f"Bearer {owner}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
        },
        follow_redirects=False,
        timeout=10,
    )
    assert mcp.status_code == 200, mcp.text
    assert httpx.post(f"{url}/mcp", json=INIT, timeout=10).status_code == 401

    worker_file = tmp_path / "worker.token"
    cli.run("token", "create", "--role", "worker", "--token-file", str(worker_file), token=owner)
    worker_token = worker_file.read_text().strip()

    imported = cli.json("task", "import", str(toy_repo.task_dir), "--name", TASK, token=owner)
    assert imported["result"]["id"] == toy_repo.tree_id()

    campaign = tmp_path / "campaign.yaml"
    campaign.write_text(
        yaml.safe_dump(
            {
                "version": 1,
                "name": "cli-e2e",
                "tasks": {"names": [TASK]},
                "arms": [
                    {
                        "name": "model-a",
                        "model": "model-a",
                        "harness": {"kind": "command", "command": [PYTHON, "agent.py"]},
                        "k": 1,
                    }
                ],
            },
            sort_keys=False,
        )
    )
    cli.run("campaign", "apply", str(campaign), token=owner)  # dry run
    cli.run("campaign", "apply", str(campaign), "--apply", token=owner)
    (trial,) = cli.json("trials", "list", "--campaign", "cli-e2e", token=owner)["trials"]
    assert trial["state"] == "queued"
    cli.run("campaign", "apply", str(campaign), "--apply", token=owner)  # same spec again: no new trial
    assert len(cli.json("trials", "list", "--campaign", "cli-e2e", token=owner)["trials"]) == 1

    # the worker: its own token from a 0600 file (never the environment), an empty PATH (no
    # container runtime is probed or used)
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    worker_env = {**cli.env, "PATH": str(empty_bin), "NACRA_LOG_LEVEL": "INFO"}
    assert worker_token and (worker_file.stat().st_mode & 0o777) == 0o600
    worker = cli.start(
        "worker",
        "--work-dir",
        str(tmp_path / "work"),
        "--name",
        "cli-host",
        "--token-file",
        str(worker_file),
        env=worker_env,
    )
    try:

        def committed() -> dict[str, Any] | None:
            if worker.poll() is not None:
                raise AssertionError(f"nacra worker exited:\n{worker.communicate()[0]}")
            current = cli.json("trials", "get", trial["id"], token=owner)
            return current if current["state"] == "committed" else None

        done = _wait(committed, 90, "the trial to commit")
    finally:
        code, out = _stop(worker)
    assert code == 0, out
    assert done["outcome"]["reward"] == 1.0 and done["host"]
    # the worker logs at the configured log_level (INFO here, overriding config.yaml's WARNING) with
    # timestamps: a startup line and one line per trial
    stamp = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3} INFO nacra\.worker: "
    assert re.search(stamp + r"worker cli-host joined http://\S+ as host h_\w+: 1 slot", out, re.M), out
    assert re.search(stamp + f"trial {trial['id']} attempt 1 committed: ok", out, re.M), out

    chunk = cli.json("rollout", "read", trial["id"], "output/answer.txt", token=owner)
    assert chunk["untrusted"] is True and chunk["data"].startswith(f"hello from {trial['id']}")
    rows = cli.json(
        "query", f"SELECT trial_id, state FROM trials WHERE trial_id = '{trial['id']}'", token=owner
    )
    assert rows["rows"] == [[trial["id"], "committed"]]
    hosts = {h["name"] for h in cli.json("explain", trial["id"], token=owner)["hosts"]}
    assert hosts == {"cli-host"}
    assert (home / "store").is_dir() and any((home / "store").rglob("bundle.tar.zst"))
