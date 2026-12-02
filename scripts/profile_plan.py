"""Time a campaign dry run over many tasks in-process: in all, and inside the write transaction.

It creates a throwaway home in a new temporary directory, imports ``--tasks`` small tasks into a
real git task store there (labelled ``suite=bench``), and runs ``--runs`` dry runs of a one-arm
spec (``k`` 2) that selects them all, each under a new campaign name::

    uv run python scripts/profile_plan.py --tasks 400 --runs 3

For each run it prints the total time and the time spent inside the control plane's write
transaction (``Database.tx``, outer level only) in milliseconds as JSON. Only the task store is
wired in (no policy engine, catalog or rollout store). Listing the tasks and reading every version
from git is the slow part of planning; it runs before the transaction, which only checks that the
task heads did not move meanwhile. To time older code, run it with that checkout's ``src`` first on
``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import statistics
import sys
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from nacra.control import service as service_module
from nacra.control.plane import Components, ControlPlane
from nacra.core.config import ensure_home, load_config
from nacra.core.models import CampaignSpec, Principal, Role
from nacra.tasks.store import GitTaskStore


def _task_dir(root: Path, i: int) -> Path:
    path = root / f"t{i:05d}"
    (path / "environment").mkdir(parents=True)
    (path / "tests").mkdir()
    (path / "instruction.md").write_text(f"Write hello{i}.txt\n")
    (path / "task.toml").write_text('[metadata]\nsuite = "bench"\n')
    (path / "environment" / "Dockerfile").write_text("FROM scratch\n")
    (path / "tests" / "test.sh").write_text("test -f hello.txt\n")
    return path


def _spec(name: str) -> CampaignSpec:
    return CampaignSpec.model_validate(
        {
            "name": name,
            "tasks": {"labels": {"suite": "bench"}},
            "arms": [
                {"name": "model-a", "harness": {"kind": "command", "command": ["true"]}, "model": "m", "k": 2}
            ],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tasks", type=int, default=400)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="nacra-plan-") as tmp:
        root = Path(tmp)
        config = load_config(root / "home", env={})
        ensure_home(config)
        store = GitTaskStore(config.tasks_repo, reflink=None)
        store.init()
        author = Principal(user="profile", role=Role.OWNER)
        for i in range(max(1, args.tasks)):
            store.import_dir(f"t{i:05d}", _task_dir(root / "src", i), message="import", author=author)
        plane = ControlPlane(config, Components(tasks=store))
        try:
            # the imports above bypass the API, so starting records their heads (with a warning each)
            logging.getLogger("nacra.control.plane").setLevel(logging.ERROR)
            plane.start()
            plane.bootstrap("profile")
            db, inside, depth = plane.db, [0.0], [0]
            outer = db.tx

            @contextlib.contextmanager
            def timed() -> Iterator[Any]:
                depth[0] += 1
                started = time.perf_counter()
                try:
                    with outer() as conn:
                        yield conn
                finally:
                    depth[0] -= 1
                    if depth[0] == 0:
                        inside[0] += time.perf_counter() - started

            db.tx = timed  # type: ignore[method-assign]
            api = plane.api(author)
            runs = []
            for run in range(max(1, args.runs)):
                inside[0] = 0.0
                started = time.perf_counter()
                plan = api.campaign_apply(_spec(f"bench{run}"), f"campaign.plan:profile-{run}").result
                total = (time.perf_counter() - started) * 1000
                runs.append({"total_ms": round(total, 1), "in_transaction_ms": round(inside[0] * 1000, 1)})
            planned = len(plan.create)
        finally:
            plane.close()
    report = {
        "code": service_module.__file__,
        "tasks": args.tasks,
        "planned_trials": planned,
        "runs": runs,
        "median_total_ms": statistics.median(r["total_ms"] for r in runs),
        "median_in_transaction_ms": statistics.median(r["in_transaction_ms"] for r in runs),
    }
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
