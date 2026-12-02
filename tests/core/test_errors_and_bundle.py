from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from nacra.core.bundle import BundleEntry, BundleIndex, bundle_key, cas_key, validate_member_path
from nacra.core.errors import (
    NOT_FOUND_FIXES,
    Conflict,
    LeaseLost,
    NotFound,
    PolicyDenied,
    Unavailable,
    error_from_dict,
)
from nacra.core.ids import digest_bytes


def test_policy_denied_round_trips_with_rule_and_fix() -> None:
    err = PolicyDenied("timing_needs_ssd", "run it on an SSD host", policy_hash=digest_bytes(b"p"))
    wire = err.to_dict()
    assert wire["code"] == "policy_denied" and wire["rule"] == "timing_needs_ssd"
    back = error_from_dict(wire)
    assert isinstance(back, PolicyDenied)
    assert back.rule == "timing_needs_ssd" and back.fix == "run it on an SSD host"
    assert isinstance(error_from_dict(LeaseLost("ls_x", epoch=3).to_dict()), LeaseLost)
    assert NotFound("trial", "tr_x").http_status == 404


def test_default_fixes_are_kind_specific() -> None:
    """A NotFound's default fix names what lists that kind, as an MCP tool and a CLI command, not
    tools that never list it (R3 C36)."""
    member = NotFound("bundle member", "nope.txt", trial="tr_x").details["fix"]
    assert "nacra rollout ls tr_x" in member and "WHERE trial_id = 'tr_x'" in member
    assert "nacra user list" in NotFound("user", "nosuchuser").details["fix"]
    trial = NotFound("trial", "tr_x").details["fix"]
    assert "trial_list" in trial and "nacra trials list" in trial
    assert "nacra verdict propose tr_x" in NotFound("verdict proposal", "tr_x").details["fix"]
    for kind in NOT_FOUND_FIXES:  # every template formats, with or without a trial detail
        assert "{" not in NotFound(kind, "x").details["fix"]
        assert "show what exists" not in NotFound(kind, "x").details["fix"]
    assert NotFound("gizmo", "x").details["fix"].startswith("check the gizmo name or id: brief, task_list")
    assert NotFound("trial", "tr_x", fix="ask bob").details["fix"] == "ask bob"
    back = error_from_dict(NotFound("bundle member", "nope.txt", trial="tr_x").to_dict())
    assert isinstance(back, NotFound) and back.details["fix"] == member
    # a conflict keeps the generic default only when its raise site has nothing better
    assert "decide again" in Conflict("if_version mismatch", current=2, expected=1).details["fix"]
    assert Conflict("moved", fix="commit again").details["fix"] == "commit again"


def test_unavailable_round_trips_with_its_component() -> None:
    wire = Unavailable("catalog").to_dict()
    assert wire["code"] == "unavailable" and wire["component"] == "catalog"
    back = error_from_dict(wire)
    assert isinstance(back, Unavailable) and back.http_status == 503
    assert back.details["component"] == "catalog"


def test_bundle_keys_and_paths() -> None:
    d = digest_bytes(b"x")
    assert cas_key(d).startswith(f"cas/blake3/{d[7:9]}/{d[9:11]}/")
    assert bundle_key("tr_A") == "bundles/tr_A/a1/bundle.tar.zst"
    assert bundle_key("tr_A", 2) == "bundles/tr_A/a2/bundle.tar.zst"
    for bad in ("../x", "/abs", "a/../b", "", "a\\b"):
        with pytest.raises(ValueError):
            validate_member_path(bad)


def test_bundle_index_must_be_sorted() -> None:
    d = digest_bytes(b"x")
    a = BundleEntry(path="a.txt", size=1, digest=d, offset=512)
    b = BundleEntry(path="b.txt", size=1, digest=d, storage="cas")
    now = datetime(2026, 1, 1, tzinfo=UTC)
    idx = BundleIndex(trial="tr_A", created_at=now, entries=[a, b])
    assert idx.format == "nacra-bundle/1" and idx.cas_digests == [d]
    with pytest.raises(ValidationError):
        BundleIndex(trial="tr_A", created_at=now, entries=[b, a])
