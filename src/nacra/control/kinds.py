"""Event kinds of users and tokens, re-exported from :class:`nacra.core.events.EventKind`.

Kept as a module so existing ``ck.USER_CREATED`` references keep working; the kinds themselves now live
in the core catalog.
"""

from __future__ import annotations

from nacra.core.events import EventKind

__all__ = ["TOKEN_CREATED", "TOKEN_REVOKED", "USER_CREATED"]

USER_CREATED = EventKind.USER_CREATED
TOKEN_CREATED = EventKind.TOKEN_CREATED
TOKEN_REVOKED = EventKind.TOKEN_REVOKED
