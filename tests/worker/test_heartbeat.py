from __future__ import annotations

import time

from nacra.core.errors import LeaseLost, NotFound
from nacra.core.models import TrialPhase
from nacra.worker.heartbeat import Heartbeat


def _wait(cond, timeout=5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_beats_and_reports_phase_changes(api, builders):
    trial = builders["trial"](command=["true"])
    lease = builders["lease"](f"trial:{trial.id}")
    hb = Heartbeat(api, trial.id, lease, 0.02)
    hb.set_phase(TrialPhase.STAGING)
    hb.start()
    assert _wait(lambda: api.heartbeats >= 3)
    hb.set_phase(TrialPhase.RUNNING)
    assert _wait(lambda: TrialPhase.RUNNING in api.phases)
    hb.stop()
    assert api.phases[:2] == [TrialPhase.STAGING, TrialPhase.RUNNING]
    assert not hb.lost.is_set()


def test_lease_lost_fires_once(api, builders):
    trial = builders["trial"](command=["true"])
    reasons: list[str] = []
    api.lose_lease_after = 2
    hb = Heartbeat(
        api, trial.id, builders["lease"](f"trial:{trial.id}"), 0.01, on_lost=reasons.append
    ).start()
    assert _wait(hb.lost.is_set)
    hb.stop()
    hb.mark_lost("again")
    assert len(reasons) == 1 and hb.lost_reason == reasons[0]
    assert reasons[0].startswith("lease_lost: ") and "granted again" in reasons[0]
    assert hb.beat() is False


def test_a_lost_reason_keeps_the_control_planes_message(builders, caplog):
    """Round 9 (C23): a cancel was logged as 'lease lost (lease_lost)', the message dropped."""
    import logging

    from nacra.core.errors import LeaseLost

    trial = builders["trial"](command=["true"])

    class Cancelled:
        def heartbeat(self, *a, **kw):
            raise LeaseLost("l_1", "trial cancelled: operator\nstopped it " + "x" * 500)

    hb = Heartbeat(Cancelled(), trial.id, builders["lease"](f"trial:{trial.id}"), 60)
    with caplog.at_level(logging.WARNING, logger="nacra.worker.heartbeat"):
        assert hb.beat() is False
    reason = hb.lost_reason
    assert reason is not None and reason.startswith("lease_lost: 'trial cancelled: operator stopped it xx")
    assert "\n" not in reason and len(reason) < 260
    assert "lease lost (lease_lost: 'trial cancelled" in caplog.text


class _Flaky:
    def __init__(self, exc):
        self.exc = exc
        self.calls = 0

    def heartbeat(self, *a, **kw):
        self.calls += 1
        raise self.exc


def test_transient_errors_fence_after_one_ttl_and_keep_trying(builders):
    trial = builders["trial"](command=["true"])
    lease = builders["lease"](f"trial:{trial.id}", ttl_s=10)
    now = [0.0]
    fenced: list[bool] = []
    api = _Flaky(ConnectionError("down"))
    hb = Heartbeat(api, trial.id, lease, 1.0, monotonic=lambda: now[0], on_fenced=lambda: fenced.append(True))
    assert hb.beat() is True  # still within the TTL: keep trying
    assert not hb.fenced.is_set()
    now[0] = 10.5
    # Fenced, not lost: the control plane has not said anything yet; its answer decides later.
    assert hb.beat() is True
    assert hb.fenced.is_set() and not hb.lost.is_set() and fenced == [True]
    assert hb.beat() is True and fenced == [True]  # the callback runs once


def test_fence_log_names_elapsed_and_ttl(builders, caplog):
    """The fence warning gives the time since the last renewal and the lease TTL, not the elapsed
    time labelled as the TTL (R4 C35)."""
    trial = builders["trial"](command=["true"])
    lease = builders["lease"](f"trial:{trial.id}", ttl_s=20)
    now = [0.0]
    hb = Heartbeat(_Flaky(ConnectionError("down")), trial.id, lease, 4.0, monotonic=lambda: now[0])
    now[0] = 35.2
    with caplog.at_level("WARNING", logger="nacra"):
        assert hb.beat() is True
    assert hb.fenced.is_set()
    assert f"trial {trial.id}: no lease renewal for 35s (lease TTL 20s)" in caplog.text


class _Recording:
    """Records delivered phases; fails the calls listed in ``fail_on`` (1-based) transiently."""

    def __init__(self, builders, fail_on=(), lose_after=None):
        self.builders = builders
        self.fail_on = set(fail_on)
        self.lose_after = lose_after
        self.calls = 0
        self.delivered: list[TrialPhase | None] = []

    def heartbeat(self, trial, lease_id, epoch, phase=None, message=""):
        self.calls += 1
        if self.calls in self.fail_on:
            raise ConnectionError("connection reset")
        if self.lose_after is not None and self.calls > self.lose_after:
            raise LeaseLost(lease_id)
        self.delivered.append(phase)
        return self.builders["lease"](f"trial:{trial}").model_copy(update={"id": lease_id, "epoch": epoch})


def test_a_failed_beat_keeps_its_phase_changes_queued_in_order(builders):
    trial = builders["trial"](command=["true"])
    api = _Recording(builders, fail_on={2})
    hb = Heartbeat(api, trial.id, builders["lease"](f"trial:{trial.id}"), 60.0)
    hb.set_phase(TrialPhase.STAGING)
    hb.set_phase(TrialPhase.PREPARING)
    hb.set_phase(TrialPhase.RUNNING)
    assert hb.beat() is True  # STAGING goes out, PREPARING fails: both later ones stay queued
    assert api.delivered == [TrialPhase.STAGING] and hb.pending == 2
    hb.set_phase(TrialPhase.COLLECTING)
    assert hb.flush() is True and hb.pending == 0
    assert api.delivered == [
        TrialPhase.STAGING,
        TrialPhase.PREPARING,
        TrialPhase.RUNNING,
        TrialPhase.COLLECTING,
    ]
    calls = api.calls
    assert hb.flush() is True and api.calls == calls  # nothing queued: no extra call


def test_a_lease_lost_after_finish_is_quiet(builders, caplog):
    trial = builders["trial"](command=["true"])
    api = _Recording(builders, lose_after=1)
    lost: list[str] = []
    hb = Heartbeat(api, trial.id, builders["lease"](f"trial:{trial.id}"), 60.0, on_lost=lost.append)
    hb.set_phase(TrialPhase.UPLOADING)
    assert hb.flush() is True
    hb.finish()  # the worker commits now; the commit ends the lease
    with caplog.at_level("WARNING", logger="nacra.worker.heartbeat"):
        assert hb.beat() is False  # refused: the heartbeat stops ...
    assert not hb.lost.is_set() and lost == []  # ... without declaring the lease lost
    assert "lease lost" not in caplog.text
    assert hb.beat() is False and api.calls == 2


def test_unknown_trial_counts_as_lost(builders):
    trial = builders["trial"](command=["true"])
    hb = Heartbeat(_Flaky(NotFound("trial", trial.id)), trial.id, builders["lease"](f"trial:{trial.id}"), 1.0)
    assert hb.beat() is False and hb.lost_reason == "not_found"


def test_the_first_renewal_after_a_failure_reports_the_control_plane_reachable(builders):
    trial = builders["trial"](command=["true"])
    api = _Recording(builders, fail_on={2, 3})
    reachable: list[bool] = []
    hb = Heartbeat(
        api,
        trial.id,
        builders["lease"](f"trial:{trial.id}"),
        60.0,
        on_reachable=lambda: reachable.append(True),
    )
    assert hb.beat() is True and reachable == []  # renewed, nothing failed before
    assert hb.beat() is True and hb.beat() is True and reachable == []  # failing: not reachable yet
    assert hb.beat() is True and reachable == [True]  # answered again
    assert hb.beat() is True and reachable == [True]  # once per recovery
