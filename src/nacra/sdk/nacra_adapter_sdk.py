"""A ``nacra-adapter/1`` adapter SDK in one file, with no dependencies (standard library only).

Copy this file next to your adapter and run the adapter in the framework's own environment (any
Python 3.9 or newer); it does not import Nacra. The worker starts the program, talks JSON-RPC 2.0
to it over stdin/stdout (one JSON object per line) and captures its stderr into the trial's
bundle. Params and results are plain dicts shaped as the protocol's JSON Schemas say
(``nacra/schemas/adapter/*.json``; INTERFACES section 7)::

    from nacra_adapter_sdk import Adapter, AdapterError, serve

    class Echo(Adapter):
        def describe(self):
            return {"name": "echo", "version": "1", "ports": 1}

        def prepare(self, params):
            self.out = params["output_dir"]
            port = params["ports"][0]          # from worker.loopback_ports
            ...                                # start the environment server; raise
            return {}                          # AdapterError(PREPARE_FAILED, ...) if it fails

        def run(self, params):                 # enforce params["timeout_s"] yourself
            self.progress("running", "episode 1")
            return {"duration_s": 1.0, "exit_code": 0}

        def collect(self, params):
            return {"outcome": {"status": "completed", "reward": 1.0, "passed": True}}

        def classify(self, params):
            return {"kind": "ok"}

    if __name__ == "__main__":
        serve(Echo())

The SDK enforces the call order (each method at most once, in protocol order; ``shutdown`` at any
time), answers a method the adapter lacks with ``-32601``, turns an exception into ``-32603``, calls
``cancel()`` on the worker's ``cancel`` notification (from a reader thread, while a call runs) and
on end of input during a call, and after ``shutdown`` calls ``close()``, flushes logging, stdout and
stderr and ends the process with ``os._exit`` (no wait on a blocked read; ``atexit`` handlers do not
run: clean up in ``close()``). A reason in ``AdapterError(..., data={"reason": ...})`` becomes the
attempt's infra reason; ``data={"host_local": True}`` on a ``describe`` or ``prepare`` error says
this host cannot run the trial (it is retried on another host without using an attempt).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import sys
import threading
from collections.abc import Callable
from typing import Any

__all__ = [
    "CANCELLED",
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "METHODS",
    "PREPARE_FAILED",
    "PROTOCOL",
    "UNSUPPORTED",
    "Adapter",
    "AdapterError",
    "serve",
]

PROTOCOL = "nacra-adapter/1"
METHODS = ("describe", "prepare", "run", "collect", "classify", "shutdown")
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603
PREPARE_FAILED = -32010  # the task could not be staged or the environment not started (infra, retried)
UNSUPPORTED = -32011  # harness kind, version or agent not supported (infra, not retried)
CANCELLED = -32012

log = logging.getLogger("nacra_adapter_sdk")


class AdapterError(Exception):
    """An error answer: ``code`` (one of the constants above), ``message``, optional ``data``
    (``reason``: the infra reason; ``host_local``: this host cannot run the trial)."""

    def __init__(self, code: int, message: str, data: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data

    def to_rpc(self) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message[:2000]}
        if self.data is not None:
            error["data"] = self.data
        return error


class Adapter:
    """Override the methods you need; each gets the params dict and returns the result dict."""

    _send: Callable[[dict[str, Any]], None] | None = None

    def describe(self) -> dict[str, Any]:
        raise AdapterError(METHOD_NOT_FOUND, "describe is not implemented")

    def progress(self, phase: str = "running", message: str = "") -> None:
        """Send a ``progress`` notification (the worker reports the phase; any thread)."""
        if self._send is not None:
            self._send(
                {"jsonrpc": "2.0", "method": "progress", "params": {"phase": phase, "message": message[:500]}}
            )

    def cancel(self) -> None:
        """The worker asked to stop (or went away during a call): stop what ``run`` started."""

    def close(self) -> None:
        """Called once at the end, after ``shutdown`` or end of input."""


class _Server:
    def __init__(self, adapter: Adapter, stdin: Any, stdout: Any) -> None:
        self.adapter = adapter
        self._in = stdin
        self._out = stdout
        self._lock = threading.Lock()
        self._queue: queue.Queue[Any] = queue.Queue()
        self._busy = threading.Event()
        self._shutdown = False
        self._seen: set = set()
        self._last = -1
        adapter._send = self.send

    def send(self, msg: dict[str, Any]) -> None:
        data = (json.dumps(msg, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
        with self._lock:
            self._out.write(data)
            self._out.flush()

    def _cancel(self) -> None:
        try:
            self.adapter.cancel()
        except Exception:  # cancel never kills the reader
            log.exception("adapter cancel failed")

    def _reader(self) -> None:
        for raw in iter(self._in.readline, b""):
            line = raw.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except (ValueError, RecursionError):  # not JSON, or nested deeper than json parses
                self.send(
                    {"jsonrpc": "2.0", "id": None, "error": {"code": PARSE_ERROR, "message": "parse error"}}
                )
                continue
            if isinstance(msg, dict) and "id" not in msg:
                if msg.get("method") == "cancel":
                    self._cancel()
                continue
            if isinstance(msg, dict) and msg.get("method") == "shutdown":
                self._shutdown = True  # the worker closes stdin right after shutdown
            self._queue.put(msg)
        if self._busy.is_set() and not self._shutdown:
            self._cancel()  # the worker went away mid-call
        self._queue.put(None)

    def _check_order(self, method: str) -> None:
        if method not in METHODS:
            raise AdapterError(METHOD_NOT_FOUND, f"unknown method {method!r}")
        if method in self._seen:
            raise AdapterError(INVALID_REQUEST, f"{method} was already called")
        index = METHODS.index(method)
        if method != "shutdown" and index < self._last:
            raise AdapterError(INVALID_REQUEST, f"{method} called out of order")
        self._seen.add(method)
        if method != "shutdown":
            self._last = index

    def _dispatch(self, method: str, params: Any) -> Any:
        self._check_order(method)
        if method == "shutdown":
            return None
        fn = getattr(self.adapter, method, None)
        if fn is None:
            raise AdapterError(METHOD_NOT_FOUND, f"{method} is not implemented")
        if method == "describe":
            result = fn()
            if isinstance(result, dict):
                result.setdefault("protocol", PROTOCOL)
            return result
        if params is not None and not isinstance(params, dict):
            raise AdapterError(INVALID_PARAMS, f"params of {method} must be an object")
        return fn(params or {})

    def serve(self) -> int:
        threading.Thread(target=self._reader, name="adapter-sdk-reader", daemon=True).start()
        try:
            while True:
                msg = self._queue.get()
                if msg is None:
                    break
                req_id = msg.get("id") if isinstance(msg, dict) else None
                if (
                    not isinstance(msg, dict)
                    or msg.get("jsonrpc") != "2.0"
                    or not isinstance(msg.get("method"), str)
                ):
                    error = {"code": INVALID_REQUEST, "message": "invalid request"}
                    self.send({"jsonrpc": "2.0", "id": req_id, "error": error})
                    continue
                method = msg["method"]
                self._busy.set()
                try:
                    result = self._dispatch(method, msg.get("params"))
                    self.send({"jsonrpc": "2.0", "id": req_id, "result": result})
                except AdapterError as exc:
                    self.send({"jsonrpc": "2.0", "id": req_id, "error": exc.to_rpc()})
                except Exception as exc:
                    log.exception("adapter %s failed", method)
                    error = {"code": INTERNAL_ERROR, "message": (f"{type(exc).__name__}: {exc}")[:500]}
                    self.send({"jsonrpc": "2.0", "id": req_id, "error": error})
                finally:
                    self._busy.clear()
                if method == "shutdown":
                    break
        finally:
            try:
                self.adapter.close()
            except Exception:
                log.exception("adapter close failed")
        return 0


def serve(adapter: Adapter, *, exit_process: bool = True) -> int:
    """Serve ``adapter`` on this process's stdin/stdout until ``shutdown`` or end of input, then
    end the process (``exit_process=False`` returns the exit code instead)."""
    code = _Server(adapter, sys.stdin.buffer, sys.stdout.buffer).serve()
    if exit_process:
        logging.shutdown()
        for stream in (sys.stdout, sys.stderr):
            with contextlib.suppress(Exception):
                stream.flush()
        os._exit(code)
    return code
