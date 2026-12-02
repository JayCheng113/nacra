"""Time the database reads of a global ``brief`` in-process, on an existing home.

Run it on a copy of a home's ``nacra.db`` (opening the database creates the indexes of the code you
run, so do not point it at the home of a running nacrad)::

    mkdir /tmp/brief-home && sqlite3 HOME/nacra.db ".backup /tmp/brief-home/nacra.db"
    uv run python scripts/profile_brief.py /tmp/brief-home --runs 15

It builds the part of the brief that ``build_brief`` caches between commits
(``nacra.control.brief._stored_brief`` with scope ``all``) ``--runs`` times, with no components
wired in (no task store, policy engine or catalog: only what the database holds), and prints the
home's trial and campaign counts, the indexes on ``trials`` and the first, median, minimum and
maximum time in milliseconds as JSON. To time older code, run it with that checkout's ``src`` first
on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from nacra.control import brief as brief_module
from nacra.control.plane import Components, ControlPlane
from nacra.core.config import load_config
from nacra.core.models import Principal, Role


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("home", type=Path, help="a home (a copy) whose nacra.db to read")
    parser.add_argument("--runs", type=int, default=15)
    args = parser.parse_args()
    plane = ControlPlane(load_config(args.home, env={}), Components())
    try:
        db = plane.db
        trials = db.query_one("SELECT COUNT(*) AS n FROM trials")
        campaigns = db.query_one("SELECT COUNT(*) AS n FROM campaigns")
        indexes = db.query("SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'trials'")
        me = Principal(user="profile", role=Role.OWNER)
        times = []
        for _ in range(max(1, args.runs)):
            started = time.perf_counter()
            brief_module._stored_brief(plane, me, "all", None)
            times.append((time.perf_counter() - started) * 1000)
    finally:
        plane.close()
    report = {
        "code": brief_module.__file__,
        "trials": trials["n"] if trials is not None else 0,
        "campaigns": campaigns["n"] if campaigns is not None else 0,
        "trial_indexes": sorted(r["name"] for r in indexes),
        "runs": len(times),
        "first_ms": round(times[0], 1),
        "median_ms": round(statistics.median(times), 1),
        "min_ms": round(min(times), 1),
        "max_ms": round(max(times), 1),
    }
    sys.stdout.write(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
