"""Round 9 merge (C34 follow-up): MCP bundle reads (``rollout_read``, ``rollout_search``) run on a
thread limiter of their own, so reads waiting for the decompression budget never hold the threads
every other MCP tool runs on."""

from __future__ import annotations

import threading
from typing import Any

import anyio
import anyio.to_thread
from mcp import Client

from nacra.mcp import build_server, static_provider

TRIAL = "tr_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C"


async def test_brief_answers_while_bundle_reads_fill_their_pool(control, plane, monkeypatch) -> None:
    release = threading.Event()
    lock = threading.Lock()
    running = {"now": 0, "most": 0}
    fake = type(control)
    plain_read = fake.rollout_read

    def blocked_read(self: Any, *args: Any, **kwargs: Any):
        with lock:
            running["now"] += 1
            running["most"] = max(running["most"], running["now"])
        try:
            release.wait(10)
            return plain_read(self, *args, **kwargs)
        finally:
            with lock:
                running["now"] -= 1

    monkeypatch.setattr(fake, "rollout_read", blocked_read)
    default = anyio.to_thread.current_default_thread_limiter()
    saved = default.total_tokens
    default.total_tokens = 2  # fewer default threads than the blocked reads below
    try:
        server = build_server(static_provider(control), read_threads=1)
        async with Client(server) as client, anyio.create_task_group() as tg:
            for _ in range(3):
                tg.start_soon(client.call_tool, "rollout_read", {"trial": TRIAL, "path": "a.txt"})
            await anyio.sleep(0.3)
            with anyio.fail_after(5):  # before: the reads held every default thread
                brief = await client.call_tool("brief", {})
            assert not brief.is_error
            assert running["most"] == 1  # one read at a time: the others wait without a thread
            release.set()
    finally:
        release.set()
        default.total_tokens = saved
