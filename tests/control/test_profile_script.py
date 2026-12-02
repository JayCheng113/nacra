"""scripts/profile_brief.py, which the README's brief sizing figures come from, keeps working."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest
from control_fakes import WORKER, Env, spec

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "profile_brief.py"


def test_profile_brief_reports_the_home_and_its_timings(env: Env, monkeypatch, capsys) -> None:
    env.task("t1")
    env.apply(spec(k=3))
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(env.plane.config.home), "--runs", "2"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report["trials"] == 3 and report["campaigns"] == 1 and report["runs"] == 2
    assert "trials_progress" in report["trial_indexes"]
    assert 0 < report["min_ms"] <= report["median_ms"] <= report["max_ms"]


PLAN_SCRIPT = SCRIPT.with_name("profile_plan.py")


def test_profile_plan_reports_the_time_inside_the_write_transaction(monkeypatch, capsys) -> None:
    """scripts/profile_plan.py, which the README's planning figures come from, keeps working."""
    monkeypatch.setattr(sys, "argv", [str(PLAN_SCRIPT), "--tasks", "3", "--runs", "2"])
    runpy.run_path(str(PLAN_SCRIPT), run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report["tasks"] == 3 and report["planned_trials"] == 6 and len(report["runs"]) == 2
    for run in report["runs"]:
        assert 0 < run["in_transaction_ms"] < run["total_ms"]


PHASES_SCRIPT = SCRIPT.with_name("bench_phases.py")


def test_bench_phases_reports_phase_medians_and_commits_per_trial(env: Env, monkeypatch, capsys) -> None:
    """scripts/bench_phases.py (env-services P0) reads per-phase medians from a home's event log
    and counts the write path's SQLite commits per trial."""
    from nacra.core.models import TrialPhase

    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    api = env.api(WORKER)
    for phase in (TrialPhase.STAGING, TrialPhase.RUNNING, TrialPhase.UPLOADING):
        env.clock.advance(2)
        api.heartbeat(assignment.trial.id, assignment.lease.id, assignment.lease.epoch, phase=phase)
    env.clock.advance(1)
    env.commit(assignment)
    db = env.plane.config.db_path
    monkeypatch.setattr(sys, "argv", [str(PHASES_SCRIPT), "--db", str(db), "--commits", "3", "--json"])
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(PHASES_SCRIPT), run_name="__main__")
    assert done.value.code == 0
    report = json.loads(capsys.readouterr().out)
    (summary,) = report["phases"].values()
    assert summary["attempts"] == 1 and summary["lease_to_commit"] == 7.0
    assert summary["leased->staging"] == 2.0 and summary["uploading->committed"] == 1.0
    write = report["write_path"]
    assert write["trials"] == 3 and write["events_per_trial"] > 0
    # put_upload writes nothing (env-services P0): one fewer commit per uploaded object than before
    assert write["commits_per_trial"] <= 13
