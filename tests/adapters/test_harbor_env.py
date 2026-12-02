from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from nacra.adapters.base import AdapterError
from nacra.adapters.harbor_env import (
    FixedInstaller,
    UvToolInstaller,
    UvVenvInstaller,
    _normalize_lock,
    check_exact_version,
)
from nacra.core.adapter_rpc import RpcErrorCode


@pytest.mark.parametrize("version", ["0.27.0", "1.2", "1.2.0rc1", "0.25.1.post2", "2.0.0.dev3"])
def test_exact_versions_are_accepted(version):
    assert check_exact_version(version) == version


@pytest.mark.parametrize(
    "version", [None, "", "0.27.*", ">=0.27", "~=0.27", "0.27 ", "latest", "0.27,0.28", "v0.27"]
)
def test_ranges_are_refused(version):
    if version == "0.27 ":
        assert check_exact_version(version) == "0.27"
        return
    with pytest.raises(AdapterError) as exc:
        check_exact_version(version)
    assert exc.value.code == RpcErrorCode.UNSUPPORTED


def test_lock_hash_ignores_comments():
    assert _normalize_lock("# header\nharbor==1.0  # via x\n\npkg==2\n") == b"harbor==1.0\npkg==2\n"


def test_venv_installer_builds_once_per_pin(tmp_path, fake_uv):
    uv, log = fake_uv
    inst = UvVenvInstaller(tmp_path / "adapters", uv=str(uv), python="3.12")
    a = inst.ensure("0.27.0")
    b = inst.ensure("0.27.0")
    c = inst.ensure("0.26.0", with_pins=["litellm==1.0.0"])
    assert a == b and a.lock_hash and a.argv[0].endswith("venv/bin/harbor")
    assert c.lock_hash != a.lock_hash and c.path != a.path
    assert inst.installed_versions() == ["0.26.0", "0.27.0"]
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert [c[:2] for c in calls].count(["pip", "compile"]) == 2
    compile_call = next(c for c in calls if c[:2] == ["pip", "compile"])
    assert "--python-version" in compile_call and "3.12" in compile_call
    out = subprocess.run([*a.argv, "--version"], capture_output=True, text=True, check=True).stdout
    assert "0.27.0" in out
    index = json.loads((tmp_path / "adapters" / "harbor-index.json").read_text())
    assert {e["version"] for e in index.values()} == {"0.26.0", "0.27.0"}


def test_venv_installer_rebuilds_a_half_built_environment(tmp_path, fake_uv):
    uv, _ = fake_uv
    inst = UvVenvInstaller(tmp_path / "adapters", uv=str(uv))
    first = inst.ensure("0.27.0")
    assert first.path is not None
    (first.path / "ready.json").unlink()
    again = inst.ensure("0.27.0")
    assert again.lock_hash == first.lock_hash and (again.path / "ready.json").is_file()


def test_venv_installer_reports_uv_failures(tmp_path):
    def runner(argv, **kw):
        return subprocess.CompletedProcess(argv, 1, stdout="", stderr="error: no matching distribution\n")

    inst = UvVenvInstaller(tmp_path / "adapters", runner=runner)
    with pytest.raises(AdapterError) as exc:
        inst.ensure("0.27.0")
    assert exc.value.code == RpcErrorCode.PREPARE_FAILED and "no matching distribution" in exc.value.message


def test_extra_pins_must_be_exact(tmp_path, fake_uv):
    uv, _ = fake_uv
    with pytest.raises(AdapterError):
        UvVenvInstaller(tmp_path / "a", uv=str(uv)).ensure("0.27.0", with_pins=["litellm>=1"])


def test_uv_tool_installer_argv():
    inst = UvToolInstaller(uv="/opt/uv", python="3.12").ensure("0.27.0", with_pins=["pkg==1"])
    assert inst.argv == [
        "/opt/uv",
        "tool",
        "run",
        "--python",
        "3.12",
        "--from",
        "harbor==0.27.0",
        "--with",
        "pkg==1",
        "harbor",
    ]
    assert inst.lock_hash is None


def test_fixed_installer_checks_the_reported_version(fake_harbor: Path):
    inst = FixedInstaller(str(fake_harbor))
    assert inst.installed_versions() == ["0.27.0"]
    assert inst.ensure("0.27.0").argv == [str(fake_harbor)]
    with pytest.raises(AdapterError):
        inst.ensure("0.28.0")
    with pytest.raises(AdapterError):
        inst.ensure("0.27.0", with_pins=["x==1"])
