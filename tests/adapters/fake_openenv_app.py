"""A dependency-free ASGI app standing in for an OpenEnv environment server in the adapter tests.

The tests copy it into a task's ``environment/`` as ``envapp.py``; the OpenEnv adapter serves it
with ``uvicorn envapp:<name>``. ``app`` answers ``/health`` with 200, ``sick`` with 503 (it never
becomes ready), and ``GET /die`` makes either exit shortly after answering (a server that crashes
mid-episode).
"""

from __future__ import annotations

import os
import threading


def _make(health_status: int):
    async def app(scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                message = await receive()
                if message["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif message["type"] == "lifespan.shutdown":
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        path = scope["path"]
        status = health_status if path == "/health" else 200 if path == "/die" else 404
        await send(
            {"type": "http.response.start", "status": status, "headers": [(b"content-type", b"text/plain")]}
        )
        await send({"type": "http.response.body", "body": b"ok"})
        if path == "/die":
            threading.Timer(0.1, os._exit, args=(7,)).start()

    return app


app = _make(200)
sick = _make(503)
