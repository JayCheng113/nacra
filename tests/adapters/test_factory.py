from __future__ import annotations

import sys

import pytest

from nacra.adapters.command import CommandAdapter
from nacra.adapters.factory import DefaultAdapterFactory
from nacra.adapters.rpc import SubprocessAdapter
from nacra.core.errors import InvalidRequest
from nacra.core.interfaces import Adapter, AdapterFactory


def test_kinds_and_protocols(tmp_path, make_trial):
    factory = DefaultAdapterFactory(tmp_path / "adapters", programs={"toy": [sys.executable, "-c", "pass"]})
    assert isinstance(factory, AdapterFactory)
    assert factory.kinds() == ["command", "harbor", "nemogym", "openenv", "toy"]
    adapter = factory.create(make_trial(command=["true"]), work_dir=tmp_path / "w")
    assert isinstance(adapter, CommandAdapter) and isinstance(adapter, Adapter)


def test_unknown_kind_is_invalid(tmp_path, make_trial):
    with pytest.raises(InvalidRequest):
        DefaultAdapterFactory(tmp_path).create(make_trial(kind="mystery"), work_dir=tmp_path / "w")


def test_builtin_kinds_cannot_be_replaced(tmp_path):
    with pytest.raises(ValueError):
        DefaultAdapterFactory(tmp_path, programs={"harbor": ["x"]})


def test_children_never_inherit_the_worker_token_or_ambient_keys(tmp_path):
    environ = {
        "PATH": "/usr/bin",
        "HOME": "/home/w",
        "LC_ALL": "C.UTF-8",
        "DOCKER_HOST": "unix:///run/docker.sock",
        "NACRA_TOKEN": "sk-test-FAKE-worker",
        "ANTHROPIC_API_KEY": "sk-test-FAKE-ambient",
        "AWS_SECRET_ACCESS_KEY": "FAKE",
        "UV_INDEX_URL": "https://user:FAKE@index.example/simple",
    }
    env = DefaultAdapterFactory(tmp_path, environ=environ).base_env()
    assert env == {
        "PATH": "/usr/bin",
        "HOME": "/home/w",
        "LC_ALL": "C.UTF-8",
        "DOCKER_HOST": "unix:///run/docker.sock",
    }
    extra = DefaultAdapterFactory(
        tmp_path, environ={"MY_SETTING": "1"}, extra_passthrough=["MY_SETTING"]
    ).base_env()
    assert extra == {"MY_SETTING": "1"}


def test_registered_program_runs_as_a_subprocess(tmp_path, make_trial, toy_adapter_argv):
    factory = DefaultAdapterFactory(tmp_path / "adapters", programs={"toy": toy_adapter_argv})
    adapter = factory.create(make_trial(kind="toy"), work_dir=tmp_path / "w", log_dir=tmp_path / "logs")
    try:
        assert isinstance(adapter, SubprocessAdapter)
        assert adapter.describe().name == "toy"
    finally:
        adapter.close()
    assert (tmp_path / "logs" / "rpc.jsonl").is_file()


def test_harbor_argv(tmp_path):
    argv = DefaultAdapterFactory(tmp_path / "a", uv="/opt/uv", harbor_executable="/opt/harbor").harbor_argv()
    assert argv[1:3] == ["-m", "nacra.adapters.harbor"]
    assert argv[argv.index("--adapters-dir") + 1] == str(tmp_path / "a")
    assert argv[-2:] == ["--harbor-executable", "/opt/harbor"]
    assert argv[argv.index("--result-max-bytes") + 1] == str(16 * 1024 * 1024)  # message_max_bytes
