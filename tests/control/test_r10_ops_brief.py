"""Round 10, control-plane operator texts (group G4): brief notes for withheld release logs and the
reasons of held trials, escaped release details, store verify listing every failure and fix texts
a CLI user can follow."""

from __future__ import annotations

from pathlib import Path

from control_fakes import ALICE, ALICE_AGENT, WORKER, Env, spec

from nacra.core.models import Classification, ClassKind

PREPARE_FAILED = Classification(kind=ClassKind.INFRA, reason="prepare-failed", retryable=False)


def _failed_item(env: Env):  # type: ignore[no-untyped-def]
    (item,) = [a for a in env.api(ALICE_AGENT).brief().attention if a.kind == "failed"]
    return item


def test_brief_counts_failed_attempts_whose_release_logs_were_withheld(env: Env) -> None:
    """C10: INTERFACES says brief tells why a released attempt's logs are missing; the failed item
    counts the attempts whose release detail carries the worker's 'logs withheld'/'logs not kept'
    note, before the untrusted reasons."""
    env.task("t1")
    env.task("t2")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    notes = [
        ("env start failed; logs withheld: the scrubber found regex:x", "withheld"),
        # round 11 review: the same words written by the adapter, with no worker record, count nothing
        ("env start failed; logs withheld: the scrubber found regex:x", None),
    ]
    for note, logs in notes:
        a = env.lease(host)
        assert a is not None
        env.api(WORKER).release_trial(
            a.trial.id, a.lease.id, a.lease.epoch, PREPARE_FAILED, env.op(), note, logs=logs
        )
    item = _failed_item(env)
    advice, _ = item.summary.split("; last reasons (untrusted trial text): ")
    assert advice.startswith("2 failed trial(s) in camp")
    assert "1 of their attempt(s) were released with logs withheld" in advice
    assert "nacra trials get <trial>" in advice


def test_brief_failed_item_says_nothing_about_logs_when_none_were_withheld(env: Env) -> None:
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    a = env.lease(host)
    assert a is not None
    env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, PREPARE_FAILED, env.op(), "plain")
    assert "withheld" not in _failed_item(env).summary


def test_interfaces_does_not_spell_the_workers_retry_window_as_a_key() -> None:
    """R9-CH-6 nit (folded into C10): the worker's 60 s retry window is a fixed value, not a config
    key, so INTERFACES does not name the internal field `retry_window_s`."""
    text = (Path(__file__).resolve().parents[2] / "docs" / "INTERFACES.md").read_text()
    assert "retry_window_s" not in text


def test_a_release_detail_is_stored_with_terminal_controls_escaped(env: Env) -> None:
    """C13 (R9-T4): the worker's release detail reaches history[].detail and the events with its
    bidi, ESC and line characters escaped, never raw."""
    from nacra.control.service import RELEASE_DETAIL_MAX, release_note

    env.task("t1")
    host = env.host()
    env.apply(spec(k=1, max_attempts=1))
    a = env.lease(host)
    assert a is not None
    raw = "ctrl\u202e\x1b[31m msg\nforged line"
    env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, PREPARE_FAILED, env.op(), raw)
    (record,) = env.plane.repo.require_trial(a.trial.id).history
    assert record.detail == "ctrl\\u202e\\x1b[31m msg\\nforged line"
    for event in env.plane.events.read(0):
        text = str(event.data)
        assert "\u202e" not in text and "\x1b" not in text
    # a long detail is cut to the bound without splitting an escape
    long = release_note("x" * 497 + "\x1b" * 10)
    assert long is not None and long == "x" * 497 and len(long) <= RELEASE_DETAIL_MAX
    assert release_note("a" * 495 + "\u202e" * 3) == "a" * 495
    assert release_note("") is None


def _host_local_release(env: Env, host: str, reason: str) -> None:
    a = env.lease(host)
    assert a is not None
    infra = Classification(kind=ClassKind.INFRA, reason=reason, retryable=True)
    env.api(WORKER).release_trial(a.trial.id, a.lease.id, a.lease.epoch, infra, env.op())


def _held_item(env: Env):  # type: ignore[no-untyped-def]
    (item,) = [a for a in env.api(ALICE_AGENT).brief(budget_tokens=20000).attention if a.kind == "held"]
    return item


def test_the_held_item_names_the_last_release_reasons(env: Env) -> None:
    """C24: the held-after-host-local-releases item names the trials' last release reasons, the
    worker's own by name."""
    env.task("t1")
    env.task("t2")
    env.apply(spec(k=1))
    _host_local_release(env, env.host("host-a"), "loopback-ports-unavailable")
    _host_local_release(env, env.host("host-b"), "loopback-ports-unavailable")
    item = _held_item(env)
    assert item.summary.endswith("; last release reasons: loopback-ports-unavailable 2")
    assert not item.untrusted


def test_the_held_item_quotes_an_adapters_host_local_reason(env: Env) -> None:
    env.task("t1")
    env.apply(spec(k=1))
    _host_local_release(env, env.host("host-a"), "host-local:gpu\u202ebusy")
    item = _held_item(env)
    quote = '"host-local:gpu\\u202ebusy" 1'
    assert f"last release reasons (quoted: untrusted adapter text): {quote}" in item.summary
    assert "\u202e" not in item.summary and item.untrusted


def test_the_controller_lease_fix_names_the_cli_command(env: Env) -> None:
    """C26: the core.campaign.controller refusal names the CLI command that takes the lease."""
    import pytest

    from nacra.core.errors import PolicyDenied

    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    a = env.lease(host)
    assert a is not None
    agent = env.api(ALICE_AGENT)
    lease = agent.campaign_get("camp").controller
    assert lease is not None
    agent.controller_release("camp", lease.id, env.op("controller.release"))
    with pytest.raises(PolicyDenied) as err:
        env.api(ALICE_AGENT).trial_cancel([a.trial.id], "not needed", env.op("trial.cancel"))
    assert err.value.rule == "core.campaign.controller"
    assert "controller_acquire(campaign='camp') (CLI: nacra campaign acquire camp)" in err.value.fix


def test_a_deep_verify_lists_unreferenced_attempt_directories(env: Env) -> None:
    """C30 (interim; store GC stays deferred): an attempt that uploaded its objects but whose commit
    never arrived leaves bundles/<trial>/a1/ that nothing references; a deep verify lists it without
    failing, a plain one does not look."""
    env.task("t1")
    host = env.host()
    env.apply(spec(k=1))
    first = env.lease(host)
    assert first is not None
    env.upload(first)  # uploaded, then the lease is lost before the commit
    infra = Classification(kind=ClassKind.INFRA, reason="image-pull", retryable=True)
    env.api(WORKER).release_trial(first.trial.id, first.lease.id, first.lease.epoch, infra, env.op())
    env.clock.advance(7200)
    second = env.lease(env.host("host-b"))
    assert second is not None and second.trial.id == first.trial.id
    env.commit(second)
    owner = env.api(ALICE)
    deep = owner.store_verify(deep=True)
    assert deep.ok == 1 and not deep.failed
    assert deep.unreferenced == [f"bundles/{first.trial.id}/a1/"]
    assert owner.store_verify().unreferenced == []
