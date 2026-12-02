"""Example only: a third-party adapter built on the zero-dependency SDK (``nacra_adapter_sdk.py``).

It runs in its own environment, without Nacra installed: ``nacra examples DIR`` writes the SDK
next to it (from a checkout, copy it: ``cp "$(python -c 'import nacra.sdk as s; print(s.SDK_PATH)')" .``)
and register it on a worker::

    worker:
      adapters:
        echo: [/path/to/framework-venv/bin/python, -s, /path/to/echo_adapter.py]
      loopback_ports: "7800-7899"

The "environment" here is a loopback echo server the adapter starts in ``prepare`` on the port the
worker allocated (``describe`` asks for one), so several slots never collide; a server that does
not start fails ``prepare`` with a reason, and the worker keeps the adapter's stderr in a release
bundle. ``run`` sends the task's instruction to it and the episode is "solved" when it comes back.
"""

from __future__ import annotations

import json
import logging
import pathlib
import socket
import sys
import threading
import time

from nacra_adapter_sdk import PREPARE_FAILED, Adapter, AdapterError, serve

log = logging.getLogger("echo")


class Echo(Adapter):
    def __init__(self) -> None:
        self.server: socket.socket | None = None
        self.port = 0
        self.out = pathlib.Path(".")
        self.instruction = ""
        self.reward = 0.0

    def describe(self) -> dict:
        return {"name": "echo", "version": "1", "ports": 1, "capabilities": ["trajectory"]}

    def _serve(self) -> None:
        assert self.server is not None
        while True:
            try:
                conn, _ = self.server.accept()
            except OSError:
                return
            with conn:
                conn.sendall(conn.recv(65536))

    def prepare(self, params: dict) -> dict:
        self.out = pathlib.Path(params["output_dir"])
        self.port = params["ports"][0]
        task = pathlib.Path(params["task_dir"]) / "instruction.md"
        self.instruction = task.read_text() if task.is_file() else "hello"
        try:
            self.server = socket.create_server(("127.0.0.1", self.port))
        except OSError as exc:
            raise AdapterError(
                PREPARE_FAILED, f"echo server did not start: {exc}", {"reason": "env-start"}
            ) from exc
        threading.Thread(target=self._serve, daemon=True).start()
        log.info("echo server on 127.0.0.1:%d (slot %s)", self.port, params.get("slot"))
        return {}

    def run(self, params: dict) -> dict:
        t0 = time.monotonic()
        self.progress("running", "episode 1")
        with socket.create_connection(("127.0.0.1", self.port), timeout=params["timeout_s"]) as conn:
            conn.sendall(self.instruction.encode())
            answer = conn.recv(65536).decode()
        self.reward = 1.0 if answer == self.instruction else 0.0
        trajectory = {
            "messages": [
                {"role": "user", "content": self.instruction},
                {"role": "assistant", "content": answer},
            ],
            "steps": [{"index": 0, "action": self.instruction, "observation": answer, "reward": self.reward}],
            "reward": self.reward,
        }
        (self.out / "trajectory.json").write_text(json.dumps(trajectory))
        return {"duration_s": time.monotonic() - t0, "exit_code": 0}

    def collect(self, params: dict) -> dict:
        outcome = {"status": "completed", "reward": self.reward, "passed": self.reward == 1.0}
        return {
            "outcome": outcome,
            "trajectory": "trajectory.json",
            "trajectory_format": "openai-messages",
            "trajectory_format_version": "1",
        }

    def classify(self, params: dict) -> dict:
        return {"kind": "ok"}

    def close(self) -> None:
        if self.server is not None:
            self.server.close()
        log.info("echo adapter closed")


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    serve(Echo())
