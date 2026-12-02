"""Per-phase timings of trials, from a home's event log, and SQLite commits per trial.

Run from a source checkout::

    uv run python scripts/bench_phases.py --db ~/.nacra/nacra.db            # every campaign
    uv run python scripts/bench_phases.py --db ~/.nacra/nacra.db --campaign c1 --json
    uv run python scripts/bench_phases.py --commits 50                         # in-process, no home

``--db`` opens the database read-only and reads, for each trial attempt that was committed, its
``trial.leased`` event, every ``trial.phase`` event after it and its ``trial.committed`` event. It
prints, per campaign, the median seconds spent in each phase (from one phase's event to the next:
``leased->staging``, ``staging->preparing``, ..., ``uploading->committed``) and from the lease to
the commit, with the number of attempts. A phase the worker did not report (a change still queued
after a failed send when the terminal write went out) is left out of that attempt.

The event times are when nacrad received each phase, not when the worker changed it. The worker
queues every phase change and its heartbeat sends them in order, one request each (a change wakes
the heartbeat thread; the terminal write first flushes what is still queued). A phase longer than a
request is timed to about one request's latency; for phases shorter than that (a fast trial's
``collecting``, ``scrubbing``, ``bundling``), the intervals measure heartbeat round trips instead,
and lease->commit includes about seven sequential phase sends.

``--commits N`` runs N trials through the in-process write path of
``scripts/bench_control_db.py`` (lease, phase heartbeats, upload, commit) on a temporary home and
prints the events and SQLite write transactions per trial (each write transaction counted, not
only those that appended events: ``Database.generation`` counts only the latter).

Compare runs on the same host; it measures, it does not judge.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sqlite3
import statistics
import sys
import tempfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

PHASES = ("staging", "preparing", "running", "collecting", "scrubbing", "bundling", "uploading")


def _ts(text: str) -> float:
    return datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp()


def phase_medians(db: Path, campaign: str | None = None) -> dict[str, dict[str, Any]]:
    """``{campaign: {"attempts": n, "lease_to_commit": s, "<from>-><to>": s, ...}}`` (medians)."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        sql = (
            "SELECT kind, ts, subject, campaign, data FROM events "
            "WHERE kind IN ('trial.leased', 'trial.phase', 'trial.committed')"
        )
        args: list[Any] = []
        if campaign is not None:
            sql += " AND campaign = ?"
            args.append(campaign)
        rows = conn.execute(sql + " ORDER BY seq", args).fetchall()
    finally:
        conn.close()
    open_attempts: dict[str, tuple[str, list[tuple[str, float]]]] = {}
    spans: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for kind, ts, subject, camp, data in rows:
        when = _ts(ts)
        name = camp or "(ad hoc)"
        if kind == "trial.leased":
            open_attempts[subject] = (name, [("leased", when)])
        elif kind == "trial.phase" and subject in open_attempts:
            phase = json.loads(data).get("phase")
            if isinstance(phase, str):
                open_attempts[subject][1].append((phase, when))
        elif kind == "trial.committed" and subject in open_attempts:
            name, marks = open_attempts.pop(subject)
            marks.append(("committed", when))
            per = spans[name]
            for (a, ta), (b, tb) in itertools.pairwise(marks):
                per[f"{a}->{b}"].append(tb - ta)
            per["lease_to_commit"].append(when - marks[0][1])
    out: dict[str, dict[str, Any]] = {}
    for name, per in sorted(spans.items()):
        order = ["leased", *PHASES, "committed"]

        def rank(key: str, order: list[str] = order) -> tuple[int, str]:
            head = key.split("->", 1)[0]
            return (order.index(head) if head in order else len(order), key)

        summary: dict[str, Any] = {"attempts": len(per["lease_to_commit"])}
        for key in sorted((k for k in per if k != "lease_to_commit"), key=rank):
            summary[key] = round(statistics.median(per[key]), 3)
        summary["lease_to_commit"] = round(statistics.median(per["lease_to_commit"]), 3)
        out[name] = summary
    return out


def commits_per_trial(n: int) -> dict[str, Any]:
    """Events and SQLite write transactions per trial on the in-process write path."""
    root = Path(__file__).resolve().parent
    sys.path.insert(0, str(root))
    import bench_control_db as bench  # needs the test fakes on sys.path

    with tempfile.TemporaryDirectory(prefix="nacra-bench-phases-") as tmp:
        env = bench.make_env(Path(tmp), parquet=False)
        try:
            host = bench.setup_campaign(env, n + 1, tasks=1)
            bench.run_trial(env, host)  # warm up
            head = env.plane.events.head_seq()
            done = 0
            with bench.CommitCounter(env) as commits:
                while done < n and bench.run_trial(env, host):
                    done += 1
            events = env.plane.events.head_seq() - head
        finally:
            env.plane.close()
    return {
        "trials": done,
        "events_per_trial": round(events / max(1, done), 2),
        "commits_per_trial": round(commits.n / max(1, done), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", type=Path, help="a home's nacra.db (opened read-only)")
    parser.add_argument("--campaign", help="only this campaign")
    parser.add_argument("--commits", type=int, default=0, help="also run N in-process trials")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)
    if args.db is None and not args.commits:
        parser.error("give --db, --commits or both")
    result: dict[str, Any] = {}
    if args.db is not None:
        result["phases"] = phase_medians(args.db, args.campaign)
    if args.commits:
        result["write_path"] = commits_per_trial(args.commits)
    if args.json:
        sys.stdout.write(json.dumps(result, indent=2) + "\n")
        return 0
    lines: list[str] = []
    for name, summary in result.get("phases", {}).items():
        lines.append(f"{name} ({summary['attempts']} committed attempts), median seconds:")
        lines += [f"  {key:<26} {value:>9.3f}" for key, value in summary.items() if key != "attempts"]
    if "write_path" in result:
        wp = result["write_path"]
        lines.append(
            f"write path: {wp['trials']} trials, {wp['events_per_trial']} events and "
            f"{wp['commits_per_trial']} SQLite commits per trial"
        )
    sys.stdout.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
