"""Round 9 (C23 follow-up): the worker holding a cancelled trial's lease is told the trial was
cancelled, so it can log why it stopped; any other caller learns nothing about the lease."""

from __future__ import annotations

import pytest
from control_fakes import ALICE_AGENT, WORKER, Env, spec

from nacra.core.bundle import UploadKind, UploadObject
from nacra.core.errors import LeaseLost
from nacra.core.ids import digest_bytes
from nacra.core.models import Principal, Role
from nacra.worker.heartbeat import lost_reason


def test_the_holder_of_a_cancelled_trials_lease_is_told_it_was_cancelled(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    trial, lease = assignment.trial, assignment.lease
    env.api(ALICE_AGENT).trial_cancel([trial.id], "not needed", env.op("trial.cancel"))
    with pytest.raises(LeaseLost) as err:
        env.api(WORKER).heartbeat(trial.id, lease.id, lease.epoch)
    assert f"trial {trial.id} was cancelled" in err.value.message
    assert err.value.details["trial_state"] == "cancelled"
    assert "cancelled" in lost_reason(err.value)  # what the worker logs and records


def test_another_caller_on_a_cancelled_trials_lease_learns_nothing(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    trial, lease = assignment.trial, assignment.lease
    env.api(ALICE_AGENT).trial_cancel([trial.id], "not needed", env.op("trial.cancel"))
    with pytest.raises(LeaseLost) as err:
        env.api(Principal(user="bob", role=Role.WORKER)).heartbeat(trial.id, lease.id, lease.epoch)
    assert "cancelled" not in err.value.message
    assert "trial_state" not in err.value.details


def test_the_upload_path_tells_the_holder_its_trial_was_cancelled(env: Env) -> None:
    """Round 10 (C08): a cancel noticed through the proxied upload path (for example a
    release-bundle upload retry) names the cancel too, not a plain lease loss."""
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    assignment = env.lease(host)
    assert assignment is not None
    trial, lease = assignment.trial, assignment.lease
    data = b"release bundle"
    objects = [UploadObject(kind=UploadKind.BUNDLE, digest=digest_bytes(data), size=len(data))]
    (target,) = env.api(WORKER).upload_targets(trial.id, lease.id, lease.epoch, objects)
    token = target.url.rsplit("/", 1)[1]
    env.api(ALICE_AGENT).trial_cancel([trial.id], "not needed", env.op("trial.cancel"))
    api = env.api(WORKER)
    for call in (lambda: api.check_upload(token), lambda: api.put_upload(target, data)):
        with pytest.raises(LeaseLost) as err:
            call()
        assert f"trial {trial.id} was cancelled" in err.value.message
        assert err.value.details["trial_state"] == "cancelled"
    # another caller with the token still learns nothing about the lease
    with pytest.raises(LeaseLost) as err:
        env.api(Principal(user="bob", role=Role.WORKER)).check_upload(token)
    assert "cancelled" not in err.value.message
    assert "trial_state" not in err.value.details
