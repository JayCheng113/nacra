"""Validators of names, ids and keys refuse a trailing line feed.

Python's ``re.match`` with a pattern ending in ``$`` accepts one line feed after the text, so an
in-process caller could pass ``"camp\\n"`` as a campaign, user or task name, a label key, an id or an
op_id (the HTTP schema already refused it: pydantic's patterns end at the end of the text). These
validators use ``fullmatch`` (round 7 merge, G5 follow-up of C10).
"""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from nacra.core.config import StoreTier
from nacra.core.errors import InvalidRequest
from nacra.core.ids import (
    check_op_id,
    is_digest,
    is_git_oid,
    is_ulid,
    make_op_id,
    new_id,
    parse_decision_id,
    parse_id,
)
from nacra.core.types import LabelMap

TRIAL = new_id("tr")
DIGEST = "blake3:" + "0" * 64


def test_ids_digests_and_op_ids_refuse_a_trailing_line_feed() -> None:
    assert parse_id(TRIAL)[0] == "tr" and is_ulid(TRIAL[3:]) and is_git_oid("a" * 40) and is_digest(DIGEST)
    with pytest.raises(ValueError):
        parse_id(TRIAL + "\n")
    with pytest.raises(ValueError):
        parse_decision_id("D-1\n")
    assert parse_decision_id("D-1") == 1
    assert not is_ulid(TRIAL[3:] + "\n") and not is_git_oid("a" * 40 + "\n") and not is_digest(DIGEST + "\n")
    assert check_op_id("trial.cancel:abc").warning is None
    with pytest.raises(InvalidRequest):
        check_op_id("trial.cancel:abc\n")
    with pytest.raises(InvalidRequest):
        make_op_id("trial.cancel\n", "x")


def test_names_and_label_keys_refuse_a_trailing_line_feed() -> None:
    from nacra.control.service import _check_name
    from nacra.tasks.layout import check_task_name

    assert _check_name("camp", "campaign") == "camp" and check_task_name("hello") == "hello"
    with pytest.raises(InvalidRequest, match="bad campaign name"):
        _check_name("camp\n", "campaign")
    with pytest.raises(InvalidRequest, match="bad task name"):
        check_task_name("hello\n")
    labels = TypeAdapter(LabelMap)
    assert labels.validate_python({"gpu": "a100"}) == {"gpu": "a100"}
    with pytest.raises(ValidationError, match="bad label key"):
        labels.validate_python({"gpu\n": "a100"})


def test_store_env_names_and_container_filters_refuse_a_trailing_line_feed() -> None:
    from nacra.adapters.process import ContainerReaper
    from nacra.store.blobstore import resolve_tier_options

    tier = StoreTier(name="s3", scheme="s3", options={"bucket": "b", "endpoint_env": "S3_URL\n"})
    with pytest.raises(InvalidRequest, match="must name an environment variable"):
        resolve_tier_options(tier, env={"S3_URL\n": "http://x"})
    with pytest.raises(ValueError, match="refusing to filter containers"):
        ContainerReaper(runtimes=["docker"], runner=lambda *a, **k: None).list_labelled(TRIAL + "\n")
