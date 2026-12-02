"""Round 6: control-plane texts that must lead somewhere (C35, C38)."""

from __future__ import annotations

from pathlib import Path

import pytest
from control_fakes import ALICE, CAROL, Env
from test_task_versions import write_task

from nacra.core.errors import Conflict
from nacra.core.models import Principal, Role


def test_import_edit_lease_fix_says_close_and_names_the_owner_path(env: Env, tmp_path: Path) -> None:
    """R6-NC-8: the task-import refusal under another user's task-edit lease said 'import it once
    that workspace is committed or closed', but a commit keeps the workspace open under its lease,
    and the fix did not say that an owner may close it. It says closed (a commit keeps it open), and
    for a human owner adds the owner's way on and what it costs."""
    src = write_task(tmp_path / "t1")
    env.api(ALICE).task_import("t1", str(src), env.op())
    ws = env.api(CAROL).workspace_open("t1", env.op()).result
    (src / "tests" / "test.sh").write_text("exit 1\n")
    with pytest.raises(Conflict) as err:
        env.api(ALICE).task_import("t1", str(src), env.op())
    message, fix = err.value.message, err.value.details["fix"]
    assert "committed or closed" not in message and "a commit keeps it open" in message
    assert "commit or close" not in fix and f"nacra ws close {ws.id}" in fix and "expires at" in fix
    assert f"as an owner you can close it yourself: nacra ws close {ws.id}" in fix
    assert "uncommitted edits are lost" in fix
    with pytest.raises(Conflict) as err:  # a builder cannot close another user's workspace
        env.api(Principal(user="dana", role=Role.BUILDER)).task_import("t1", str(src), env.op())
    assert (
        "as an owner" not in err.value.details["fix"]
        and f"nacra ws close {ws.id}" in err.value.details["fix"]
    )
    env.api(ALICE).workspace_close(ws.id, env.op())  # the owner's way on works
    assert env.api(ALICE).task_import("t1", str(src), env.op()).result.id == env.tasks.version("t1").id


def test_user_add_existing_names_its_roles_and_what_to_do(env: Env) -> None:
    with pytest.raises(Conflict) as caught:
        env.api(ALICE).user_create("bob", [Role.OWNER], env.op("user.create"))
    err = caught.value
    assert err.message == "user 'bob' exists with roles ['auditor', 'controller', 'viewer']"
    assert err.details["current"] == ["auditor", "controller", "viewer"] and err.details["user"] == "bob"
    fix = err.details["fix"]
    assert "roles are set when a user is added and are not changed afterwards" in fix
    assert "nacra token create --user bob --role auditor" in fix and "add a new user id" in fix
    assert "nacra user list" in fix and "decide again" not in fix
