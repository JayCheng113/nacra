"""A minimal ``nacra-adapter/1`` program for the RPC tests.

Behaviour comes from ``harness.options.mode`` in the prepare params: ``ok`` (default),
``prepare_fail``, ``prepare_host_local``, ``prepare_core_reason``, ``prepare_sleep``,
``exit_in_run`` (the process dies mid-call) or ``sleep`` (run waits for ``cancel``). It reports
whether ``TOY_KEY`` is set (never its value). ``close()`` logs a last line through
:mod:`logging`, and ``TOY_OLD_EXIT=1`` makes it end like an adapter built on an older library: a
normal interpreter exit after ``serve_stdio``.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time

from nacra.adapters.base import AdapterError, ProgressFn, progress
from nacra.adapters.rpc import serve_stdio
from nacra.core.adapter_rpc import (
    AdapterDescription,
    ClassifyParams,
    CollectParams,
    CollectResult,
    PrepareParams,
    PrepareResult,
    RunParams,
    RunResult,
)
from nacra.core.models import Classification, ClassKind, Outcome, OutcomeStatus, TrialPhase


class Toy:
    def __init__(self, on_progress: ProgressFn) -> None:
        self.on_progress = on_progress
        self.cancelled = threading.Event()
        self.mode = "ok"

    def describe(self) -> AdapterDescription:
        return AdapterDescription(name="toy", version="1", capabilities=["cancel"])

    def prepare(self, params: PrepareParams) -> PrepareResult:
        self.mode = str(params.spec.harness.options.get("mode", "ok"))
        if self.mode == "prepare_fail":
            raise AdapterError.prepare_failed("cannot build the environment")
        if self.mode == "prepare_host_local":  # declared host-local (item I2)
            raise AdapterError.unsupported(
                "version 9.9 is not installed here", reason="no-pin", host_local=True
            )
        if self.mode == "prepare_sleep":  # outlasts a setup budget (item I3)
            time.sleep(30)
        if self.mode == "prepare_core_reason":  # names a reason the control plane gives a meaning
            raise AdapterError.prepare_failed("disk", reason="work-dir-full")
        print("toy adapter prepared", file=sys.stderr)
        return PrepareResult(notes=[f"TOY_KEY set: {'yes' if os.environ.get('TOY_KEY') else 'no'}"])

    def run(self, params: RunParams) -> RunResult:
        progress(self.on_progress, TrialPhase.RUNNING, "working")
        if self.mode == "exit_in_run":
            os._exit(3)
        if self.mode == "sleep":
            t0 = time.monotonic()
            self.cancelled.wait(30)
            return RunResult(duration_s=time.monotonic() - t0, cancelled=self.cancelled.is_set())
        return RunResult(exit_code=0, duration_s=0.01)

    def collect(self, params: CollectParams) -> CollectResult:
        return CollectResult(outcome=Outcome(status=OutcomeStatus.COMPLETED, reward=1.0, passed=True))

    def classify(self, params: ClassifyParams) -> Classification:
        return Classification(kind=ClassKind.OK)

    def cancel(self) -> None:
        self.cancelled.set()

    def close(self) -> None:
        logging.getLogger("toy").warning("toy adapter closed")


if __name__ == "__main__":
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    sys.exit(serve_stdio(Toy, exit_process=os.environ.get("TOY_OLD_EXIT") != "1"))
