"""Round 9 review, C21: ``register_host``'s ``labels`` argument (``Host.labels``, which
``host_list`` serves and placement policies read as ``host.labels``) gets the same per-value text
checks as ``HostFacts.labels``."""

from __future__ import annotations

import pytest
from control_fakes import ALICE, WORKER, Env, host_facts

from nacra.core.errors import InvalidRequest


@pytest.mark.parametrize("value", ["a\x1b[31m", "a\u202eb", "a\u200bb", "x\u2028y", "x\ny"])
def test_unsafe_host_label_values_are_refused(env: Env, value: str) -> None:
    with pytest.raises(InvalidRequest) as info:
        env.api(WORKER).register_host(host_facts("lab-host"), env.op(), labels={"ok": "fine", "zone": value})
    assert info.value.details["field"] == "labels.zone"
    assert env.api(ALICE).host_list() == []


def test_plain_host_labels_are_kept(env: Env) -> None:
    host = (
        env.api(WORKER).register_host(host_facts("lab-host"), env.op(), labels={"zone": "eu-west 1"}).result
    )
    assert host.labels == {"zone": "eu-west 1"}
