"""Round 9 review (C12): sessions ended together (admission's victims) are all dropped from the
SDK's session table before the first transport's termination is awaited, so no id the session
book already forgot is served to another token in between."""

from __future__ import annotations

import anyio

from nacra.mcp import McpHttpApp


class _Transport:
    def __init__(self, live: dict[str, object], seen: list[set[str]]) -> None:
        self.is_terminated = False
        self._live = live
        self._seen = seen

    async def terminate(self) -> None:
        self._seen.append(set(self._live))  # what is still served while this one terminates
        await anyio.sleep(0)
        self.is_terminated = True


def test_ended_sessions_leave_the_sdk_table_before_any_terminate(plane) -> None:
    app = McpHttpApp(plane.for_token)
    live = app.server.session_manager._server_instances  # the SDK's table that _live_sessions reads
    assert app._live_sessions() is live
    seen: list[set[str]] = []
    for sid in ("a", "b", "c", "keep"):
        live[sid] = _Transport(live, seen)
    victims = [live["a"], live["b"], live["c"]]

    anyio.run(app._end_sessions, ["a", "b", "c"])

    assert seen == [{"keep"}] * 3
    assert all(t.is_terminated for t in victims) and set(live) == {"keep"}
