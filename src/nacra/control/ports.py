"""Whether the daemon's address is free (light: the CLI checks it before printing anything)."""

from __future__ import annotations

import errno
import socket

__all__ = ["EXIT_ADDRESS_IN_USE", "address_in_use"]

EXIT_ADDRESS_IN_USE = 5
"""Exit code of ``nacrad`` (and ``nacra serve``/``up``) when ``server.host:server.port`` is taken."""


def address_in_use(host: str, port: int) -> bool:
    """Whether binding ``host:port`` fails because something already listens there."""
    try:
        infos = socket.getaddrinfo(host or None, port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
    except OSError:
        return False  # let the server report a bad address itself
    for family, kind, proto, _, address in infos[:1]:
        with socket.socket(family, kind, proto) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)  # as uvicorn binds
            try:
                probe.bind(address)
            except OSError as exc:
                return exc.errno == errno.EADDRINUSE
    return False
