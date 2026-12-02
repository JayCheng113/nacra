"""A worker advertises the harness kinds and programs it can run, so it leases only those trials."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nacra.core.config import WorkerConfig, load_config
from nacra.worker import Worker


def test_configured_adapters_are_registered_and_advertised(tmp_path, api, scrubber, bundler) -> None:
    (tmp_path / "config.yaml").write_text(
        "worker:\n"
        "  name: lab\n"
        "  command_allow: [python3]\n"
        "  adapters:\n"
        "    lab-ok: [python3, -m, lab_adapter]\n"
    )
    cfg = load_config(tmp_path, env={})
    worker = Worker.from_config(cfg, api, scrubber=scrubber, bundler=bundler, container_runtimes=[])
    assert worker.adapters.kinds() == ["command", "harbor", "lab-ok", "nemogym", "openenv"]
    worker.start()
    facts = api.last("register_host")["facts"]
    assert facts.adapters == [
        "command",
        "harbor",
        "lab-ok",
        "nemogym",
        "openenv",
    ] and facts.command_allow == ["python3"]


def test_built_in_kinds_cannot_be_overridden() -> None:
    with pytest.raises(ValidationError):
        WorkerConfig(adapters={"command": ["my-command"]})
    with pytest.raises(ValidationError):
        WorkerConfig(adapters={"lab-ok": []})
