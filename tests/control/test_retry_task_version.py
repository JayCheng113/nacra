"""trial_retry reruns the trial's planned task version; it warns when the head moved on (R4-MCP-2)."""

from __future__ import annotations

from control_fakes import ALICE_AGENT, WORKER, Env, spec

from nacra.core.models import Trial, TrialState


def _failed(env: Env, host: str) -> Trial:
    assignment = env.lease(host)
    assert assignment is not None
    env.clock.advance(1)  # its worker started it (a lease never renewed lapses uncounted) ...
    env.api(WORKER).heartbeat(assignment.trial.id, assignment.lease.id, assignment.lease.epoch)
    env.clock.advance(env.plane.config.leases.trial_ttl_s + 1)  # ... and then went away
    env.plane.sweep()
    trial = env.plane.repo.require_trial(assignment.trial.id)
    assert trial.state is TrialState.FAILED
    return trial


def test_trial_retry_warns_when_the_task_head_moved(env: Env) -> None:
    env.task("t1")
    env.plane.reconcile_task_heads()
    host = env.host()
    env.apply(spec(k=2, max_attempts=1))
    first = _failed(env, host)
    planned = first.spec.task_version

    # nothing moved: no version warning
    quiet = env.api(ALICE_AGENT).trial_retry([first.id], "worker fixed", env.op("trial.retry"))
    assert quiet.result == [first.id] and not any("planned on" in w for w in quiet.warnings)

    # a change agent trials do not depend on (solution/): still no warning
    env.task("t1", **{"solution/solve.sh": "echo fixed > hello.txt\n"})
    env.plane.reconcile_task_heads()
    second = _failed(env, host)
    quiet = env.api(ALICE_AGENT).trial_retry([second.id], "worker fixed", env.op("trial.retry"))
    assert quiet.result == [second.id] and not any("planned on" in w for w in quiet.warnings)

    # the builder fixed the task: a retry still reruns the planned version, and says so
    head = env.task("t1", **{"environment/Dockerfile": "FROM fixed\n"})
    env.plane.reconcile_task_heads()
    third = _failed(env, host)
    retried = env.api(ALICE_AGENT).trial_retry([third.id], "fixed the task", env.op("trial.retry"))
    assert retried.result == [third.id]
    (warning,) = [w for w in retried.warnings if "planned on" in w]
    assert f"{third.id} rerun task 't1' at {planned[:12]}" in warning and head.id[:12] in warning
    assert "campaign_apply plans trials on the head" in warning
    assert "CLI: nacra campaign apply <spec> --apply" in warning  # C25: the CLI form too
    again = env.plane.repo.require_trial(third.id)
    assert again.state is TrialState.QUEUED and again.spec.task_version == planned  # by design
