"""MCP tools/list shows each caller the tools its role may call, against the real control service
(R7 A2); every call is still checked by the control plane."""

from __future__ import annotations

from pathlib import Path

from control_fakes import ALICE, ALICE_AGENT, BOB_AGENT, Env
from mcp import Client

from nacra.core.api import MCP_TOOLS
from nacra.core.errors import Unavailable
from nacra.core.models import Principal, Role
from nacra.mcp import build_server, static_provider
from nacra.mcp.server import tools_for_role

WORKSPACE_TOOLS = {"workspace_open", "workspace_commit", "workspace_rebase", "workspace_close"}
READS = {"brief", "events_wait", "task_list", "task_get", "policy_list", "trial_list"}
READS |= {"explain_placement", "results_query", "rollout_read", "rollout_search"}


async def _listed(api: object) -> list[str]:
    async with Client(build_server(static_provider(api))) as client:  # type: ignore[arg-type]
        return [t.name for t in (await client.list_tools()).tools]


async def test_tools_list_shows_a_role_only_the_tools_it_may_call(env: Env) -> None:
    """R7 A2: a controller sub-token (what `nacra hookup` mints) was offered the workspace tools,
    which always answered forbidden; a builder the campaign tools. Each now lists only its own."""
    builder = ALICE_AGENT.model_copy(update={"role": Role.BUILDER})
    viewer = Principal(user="vic", role=Role.VIEWER)
    controller = await _listed(env.api(ALICE_AGENT))
    assert controller == tools_for_role(Role.CONTROLLER)
    assert not WORKSPACE_TOOLS & set(controller)
    assert {"controller_acquire", "campaign_apply", "trial_cancel", "verdict_propose"} <= set(controller)
    built = set(await _listed(env.api(builder)))
    assert built >= WORKSPACE_TOOLS and "campaign_apply" not in built and "controller_acquire" not in built
    assert {"decision_propose", "journal_append"} <= built
    auditor = set(await _listed(env.api(BOB_AGENT)))
    assert "verdict_propose" in auditor and not WORKSPACE_TOOLS & auditor and "campaign_apply" not in auditor
    assert set(await _listed(env.api(viewer))) == READS
    assert await _listed(env.api(ALICE)) == [t.name for t in MCP_TOOLS]  # an owner sees every tool
    assert tools_for_role(Role.WORKER) == []  # a worker token has no MCP tool
    assert tools_for_role(Role.SYSTEM) == [t.name for t in MCP_TOOLS]


async def test_a_tool_left_out_of_the_list_is_still_refused_when_called(env: Env) -> None:
    """The list is a convenience: calling a tool the role may not call is refused by the control
    plane as before (forbidden, with the role gate's fix)."""
    env.task("t1")
    async with Client(build_server(static_provider(env.api(ALICE_AGENT)))) as client:
        result = await client.call_tool("workspace_open", {"task": "t1", "op_id": "workspace.open:t1"})
    assert result.is_error
    error = result.structured_content["error"]
    assert error["code"] == "forbidden" and error["role"] == "controller" and "builder" in error["fix"]


async def test_tools_list_falls_back_to_every_tool_when_the_role_cannot_be_read(env: Env) -> None:
    """The stdio shim starts while nacrad may be down: when whoami fails, every tool is listed
    (and each call is checked once nacrad answers)."""

    class Down:
        def __getattr__(self, name: str) -> object:
            def unavailable(*args: object, **kwargs: object) -> object:
                raise Unavailable("control-plane", "cannot reach the control plane")

            return unavailable

    assert await _listed(Down()) == [t.name for t in MCP_TOOLS]


def test_the_hookup_says_which_role_sees_which_tools() -> None:
    """R7 A2: the hookup mints controller sub-tokens; it says such an agent drives campaigns and that
    an agent that edits tasks needs --role builder, whose list has the workspace tools."""
    from nacra.mcp.hookup import format_hookup

    text = " ".join(format_hookup("http://127.0.0.1:7733").split())
    assert "sees the tools its sub-token's role may call" in text
    assert "mint --role builder for an agent that edits tasks (it sees the workspace tools" in text


def test_rule_4_names_the_roles_that_may_edit_tasks() -> None:
    """R7 merge (G3 follow-up, A2): tools/list now leaves the workspace tools out for a controller
    token, so rule 4 of the server instructions says editing tasks takes a builder or owner token,
    the roles the route table gives the routes that open, commit, rebase and close a workspace."""
    from nacra.core.api import ROUTES
    from nacra.core.models import Role
    from nacra.mcp import INSTRUCTIONS

    rule4 = " ".join(INSTRUCTIONS.split("\n4. ", 1)[1].split("\n5. ", 1)[0].split())
    assert "takes a builder or owner token" in rule4 and "tools/list shows only the tools" in rule4
    agents = " ".join((Path(__file__).resolve().parents[2] / "AGENTS.md").read_text().split())
    assert (
        "(it takes a builder or owner token; with a controller token the workspace tools are not listed)"
        in agents
    )
    editing = {"workspace_open", "workspace_commit", "workspace_rebase", "workspace_close"}
    roles = {r.handler: r.roles for r in ROUTES if r.handler in editing}
    assert set(roles) == editing and set(roles.values()) == {frozenset({Role.OWNER, Role.BUILDER})}


async def _call(api: object, name: str, args: dict) -> dict:
    async with Client(build_server(static_provider(api))) as client:  # type: ignore[arg-type]
        result = await client.call_tool(name, args)
    assert result.is_error
    return result.structured_content["error"]


async def test_the_role_is_gated_before_the_arguments(env: Env) -> None:
    """R8 C25: a viewer calling campaign_apply with a broken spec, or controller_release with a bad
    lease id, was told its arguments were invalid (an agent may then try to fix the arguments of a
    tool it can never call); /v1 gates the role first, and MCP now does too."""
    viewer = Principal(user="vic", role=Role.VIEWER)
    applied = await _call(env.api(viewer), "campaign_apply", {"spec": "x: [", "op_id": "campaign.apply:x"})
    assert applied["code"] == "forbidden" and "may not call campaign_apply" in applied["message"]
    released = await _call(
        env.api(viewer), "controller_release", {"campaign": "c", "lease_id": 5, "op_id": "c.r:1", "extra": 1}
    )
    assert released["code"] == "forbidden" and "controller_release" in released["message"]
    assert "controller" in released["required"]


async def test_role_refusals_name_the_tool_and_only_holdable_roles(env: Env) -> None:
    """R8 C26: a worker calling rollout_search heard "may not call rollout_read" and was told to use
    one of the roles [..., 'deliverer', ..., 'system', ...]; it now hears the tool it called and only
    roles a user can hold (system is never issued, deliverer is reserved)."""
    from nacra.control.auth import check_role
    from nacra.core.errors import Forbidden

    worker = Principal(user="wanda", role=Role.WORKER)
    args = {"trial": "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0Z", "path": "x.log", "pattern": "e"}
    error = await _call(env.api(worker), "rollout_search", args)
    assert error["message"] == "role 'worker' may not call rollout_search"
    assert error["required"] == ["auditor", "builder", "controller", "owner", "viewer"]
    assert "system" not in error["fix"] and "deliverer" not in error["fix"]
    try:  # /v1's role gate lists the same roles
        check_role(worker, "rollout_read")
    except Forbidden as exc:
        assert exc.details["required"] == error["required"]
        assert exc.message == "role 'worker' may not call rollout_read"
    else:
        raise AssertionError("a worker may not read rollouts")
