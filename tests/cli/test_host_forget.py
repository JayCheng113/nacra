"""Round 6 (C40): `nacra host forget` by host id or name; round 7 (C12): its rerun after success."""

from __future__ import annotations

import json

from nacra.core.api import EventPage
from nacra.core.ids import digest_json, make_op_id
from nacra.core.models import Event, Host, HostState


def test_host_forget_by_name(cli, fx) -> None:
    host = Host(id="h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", name="w2", state=HostState.OFFLINE, version=4)
    cli.api.responses["host_list"] = [host]
    cli.api.responses["host_forget"] = fx.mutation(host)
    shown = cli("host", "forget", "w2")
    assert shown.exit_code == 0, shown.output
    call = cli.api.last("host_forget")
    assert call["arg0"] == host.id and call["op_id"] == make_op_id("host.forget", host.id, 4)
    assert "forgot host w2 (h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C)" in shown.stdout and "as a new host" in shown.stdout
    assert cli("host", "forget", "nope").exit_code == 1


HOST_ID = "h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"


def event_log(*events: Event):  # type: ignore[no-untyped-def]
    """A fake ``events_wait`` over ``events``: those of the asked kinds after ``since``, at most
    ``limit``, as the control plane pages them."""

    def wait(**kw):  # type: ignore[no-untyped-def]
        since, kinds, limit = kw["arg0"], kw.get("kinds") or (), kw.get("limit", 200)
        found = [e for e in events if e.seq > since and (not kinds or e.kind in kinds)][:limit]
        return EventPage(events=found, next_seq=found[-1].seq if found else since, timed_out=not found)

    return wait


def _forgotten_log(cli, fx, *events: Event) -> None:
    cli.api.responses["events_wait"] = event_log(*events)


def _forgotten(fx, seq: int, host_id: str, name: str) -> Event:
    data = {"host": host_id, "name": name, "last_seen": None, "registered_by": "alice"}
    return Event(
        seq=seq,
        kind="host.forgotten",
        ts=fx.now,
        principal=fx.alice,
        subject=host_id,
        data=data,
        hash=digest_json(seq),
    )


def test_host_forget_rerun_reports_already_forgotten(cli, fx) -> None:
    """Round 7 (C12): a rerun after the forget succeeded (a lost answer) finds the host gone from
    host_list; it reports the host.forgotten event, exit 0, by name and by id, and never calls
    host_forget again."""
    cli.api.responses["host_list"] = []
    earlier = _forgotten(fx, 3, "h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0D", "w2")  # an earlier host of that name
    _forgotten_log(cli, fx, earlier, _forgotten(fx, 9, HOST_ID, "w2"))
    for ref in ("w2", HOST_ID):
        shown = cli("host", "forget", ref)
        assert shown.exit_code == 0, shown.output
        assert f"host w2 ({HOST_ID}) was already forgotten (seq 9, by alice)" in shown.stdout
    assert "host_forget" not in cli.api.names()
    call = cli.api.last("events_wait")
    assert call["kinds"] == ["host.forgotten"] and call["timeout_s"] == 0
    shown = cli("--json", "host", "forget", "w2")
    assert shown.exit_code == 0, shown.output
    body = json.loads(shown.stdout)
    assert body["host"] == HOST_ID and body["already_forgotten"] is True and body["seq"] == 9
    assert body["forgotten_by"]["user"] == "alice"


def test_host_forget_of_a_host_never_forgotten_is_still_not_found(cli, fx) -> None:
    cli.api.responses["host_list"] = []
    _forgotten_log(cli, fx, _forgotten(fx, 3, HOST_ID, "w2"))
    shown = cli("host", "forget", "w3")
    assert shown.exit_code == 1
    assert "not_found" in shown.output and "host_forget" not in cli.api.names()


def test_host_commands_with_a_worker_token_name_their_own_gate(cli, fx) -> None:
    """Round 8 (C27): host forget, drain and resume resolve the name through host_list first; a
    worker token's refusal there names the host route's gate (a controller or owner token of the
    host's user, or a human owner), not the roles that may list hosts."""
    from nacra.core.errors import Forbidden

    cli.api.responses["host_list"] = Forbidden(
        "role 'worker' may not call host_list",
        role="worker",
        required=["auditor", "builder", "controller", "deliverer", "owner", "system", "viewer"],
    )
    for action in ("forget", "drain", "resume"):
        shown = cli("host", action, "w2")
        assert shown.exit_code == 1, shown.output
        assert f"role 'worker' may not {action} a host" in shown.stderr
        assert f"host {action} needs a controller or owner token of the host's user, or a human owner" in (
            shown.stderr
        )
        assert "viewer" not in shown.stderr and "builder" not in shown.stderr
    assert not {"host_forget", "host_drain", "host_resume"} & set(cli.api.names())


def test_host_forget_rerun_by_another_user_is_refused(cli, fx) -> None:
    """Round 8 (C28): the rerun path reports success (exit 0) only to a caller who could have
    forgotten the host: its registering user or a human owner. bob, a controller of another user,
    is told who forgot it and refused (core.host.owner); a human owner gets exit 0."""
    from nacra.core.models import Principal, Role

    cli.api.responses["host_list"] = []
    _forgotten_log(cli, fx, _forgotten(fx, 9, HOST_ID, "w2"))
    cli.api.responses["whoami"] = Principal(user="bob", role=Role.CONTROLLER)
    shown = cli("host", "forget", "w2")
    assert shown.exit_code == 1, shown.output
    assert "policy_denied" in shown.stderr and "core.host.owner" in shown.stderr
    assert "was forgotten by alice (seq 9); you could not forget it" in shown.stderr
    assert "already forgotten (seq" not in shown.stdout
    # alice's agent session (her own host) and a human owner of another user may
    cli.api.responses["whoami"] = Principal(
        user="alice", role=Role.CONTROLLER, agent_session="ses_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"
    )
    assert cli("host", "forget", "w2").exit_code == 0
    cli.api.responses["whoami"] = Principal(user="root", role=Role.OWNER)
    assert cli("host", "forget", "w2").exit_code == 0
    assert "host_forget" not in cli.api.names()
