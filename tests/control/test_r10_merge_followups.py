"""Round 10 merge follow-up (C01, defence in depth): when the worker's release note says its scan of
the attempt's logs found a credential, the control plane does not store the adapter's text before
that note, which may echo the credential in a form the worker's redaction missed."""

from __future__ import annotations

from control_fakes import WORKER, Env, spec

from nacra.control.service import CANARY_DETAIL_WITHHELD, release_note
from nacra.core.bundle import SCRUB_WITHHELD_NOTE
from nacra.core.models import Classification, ClassKind

PREPARE_FAILED = Classification(kind=ClassKind.INFRA, reason="prepare-failed", retryable=False)


def test_a_release_whose_logs_held_a_credential_withholds_the_adapters_text(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    a = env.lease(host)
    assert a is not None
    note = f"{SCRUB_WITHHELD_NOTE}canary:account:a:pct, regex:generic"
    detail = f"GET /v1?k=c2stdGVzdA%3d%3d returned 401; {note}"
    env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, PREPARE_FAILED, env.op(), detail)
    (record,) = env.plane.repo.require_trial(a.trial.id).history
    assert record.detail == f"{CANARY_DETAIL_WITHHELD}; {note}"
    for event in env.plane.events.read(0):
        assert "c2stdGVzdA" not in str(event.data)


def test_a_release_detail_without_a_credential_finding_is_kept() -> None:
    regex_only = f"adapter said no; {SCRUB_WITHHELD_NOTE}regex:generic"
    assert release_note(regex_only) == regex_only
    assert (
        release_note("plain failure; logs not kept: unavailable")
        == "plain failure; logs not kept: unavailable"
    )
    # the note's own words without a canary rule after them withhold nothing
    assert release_note("canary: mentioned first; logs withheld: the scrubber found regex:x") == (
        "canary: mentioned first; logs withheld: the scrubber found regex:x"
    )
