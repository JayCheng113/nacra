"""A6 (round 7): the containers Harbor starts carry the trial's labels, so the worker's reaper
removes them after a cancel or a crash. The runtime shim adds them; a fake runtime stands in for
Docker or Podman (no real container runtime is used)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from nacra.adapters._runtime_shim import relabel
from nacra.adapters.harbor import install_runtime_shims
from nacra.adapters.process import ContainerReaper

HERE = Path(__file__).resolve().parent
LABELS = ["nacra.attempt=1", "nacra.trial=tr_x"]
FLAGS = ["--label", "nacra.attempt=1", "--label", "nacra.trial=tr_x"]


def _never(argv: list[str]) -> list[str] | None:
    raise AssertionError(f"no service listing expected: {argv}")


def test_relabel_adds_labels_where_the_cli_takes_them():
    listed: list[list[str]] = []

    def services(argv: list[str]) -> list[str]:
        listed.append(argv)
        return ["main", "db"]

    def write(names: list[str]) -> str:
        assert names == ["main", "db"]
        return "/state/labels.yaml"

    assert relabel(["run", "-d", "img"], LABELS, _never, write) == ["run", *FLAGS, "-d", "img"]
    assert relabel(["container", "create", "img"], LABELS, _never, write) == [
        "container",
        "create",
        *FLAGS,
        "img",
    ]
    assert relabel(["compose", "-p", "x", "run", "main"], LABELS, _never, write) == [
        "compose",
        "-p",
        "x",
        "run",
        *FLAGS,
        "main",
    ]
    up = ["compose", "-p", "x", "--project-directory=/env", "-f", "a.yaml", "-fb.yaml", "up", "-d"]
    assert relabel(up, LABELS, services, write) == [
        *up[:7],
        "-f",
        "/state/labels.yaml",
        "up",
        "-d",
    ]
    assert listed == [
        ["compose", "-p", "x", "--project-directory=/env", "-f", "a.yaml", "-fb.yaml", "config", "--services"]
    ]


@pytest.mark.parametrize(
    "args",
    [
        ["compose", "-p", "x", "-f", "a.yaml", "exec", "-T", "main", "run", "tests"],  # starts nothing
        ["compose", "-p", "x", "up", "-d"],  # no -f: compose finds its files itself
        ["compose", "--unknown-global", "x", "up"],  # a global option the shim does not know
        ["--unknown-global", "run", "img"],  # a runtime global option the shim does not know
        ["-D", "ps"],  # a known global option, a command that starts nothing
        ["ps", "-aq"],
        ["exec", "c1", "sh", "-c", "docker run nested"],
        [],
    ],
)
def test_relabel_leaves_other_commands_unchanged(args):
    assert relabel(args, LABELS, _never, lambda names: "/never") == args


@pytest.mark.parametrize(
    ("args", "labelled"),
    [
        (["--context", "x", "run", "img"], ["--context", "x", "run", *FLAGS, "img"]),
        (["-D", "run", "img"], ["-D", "run", *FLAGS, "img"]),
        (
            ["--host=tcp://h:2375", "-l", "debug", "create", "img"],
            ["--host=tcp://h:2375", "-l", "debug", "create", *FLAGS, "img"],
        ),
        (
            ["--tls", "--tlscert", "c.pem", "container", "run", "img"],
            ["--tls", "--tlscert", "c.pem", "container", "run", *FLAGS, "img"],
        ),
    ],
)
def test_relabel_skips_the_runtimes_global_options(args, labelled):
    """R10-T7 (round 10, C32): ``docker --context x run img`` ran unlabelled (the shim looked for
    the command in the first argument only)."""
    assert relabel(args, LABELS, _never, lambda names: "/never") == labelled


def test_relabel_labels_compose_run_dependencies_and_scale():
    """R10-T7: ``compose -f a.yml run main sh`` labelled only the one-off container, not the
    services it starts as dependencies; ``compose -f a.yml scale main=2`` was not labelled at all."""
    listed: list[list[str]] = []

    def services(argv: list[str]) -> list[str]:
        listed.append(argv)
        return ["main", "db"]

    run = ["compose", "-f", "a.yml", "run", "main", "sh"]
    assert relabel(run, LABELS, services, lambda names: "/state/l.yaml") == [
        "compose",
        "-f",
        "a.yml",
        "-f",
        "/state/l.yaml",
        "run",
        *FLAGS,
        "main",
        "sh",
    ]
    scale = ["--context", "x", "compose", "-f", "a.yml", "scale", "main=2"]
    assert relabel(scale, LABELS, services, lambda names: "/state/l.yaml") == [
        "--context",
        "x",
        "compose",
        "-f",
        "a.yml",
        "-f",
        "/state/l.yaml",
        "scale",
        "main=2",
    ]
    watch = ["compose", "-f", "a.yml", "watch"]
    assert relabel(watch, LABELS, services, lambda names: "/state/l.yaml") == [
        "compose",
        "-f",
        "a.yml",
        "-f",
        "/state/l.yaml",
        "watch",
    ]
    assert listed == [
        ["compose", "-f", "a.yml", "config", "--services"],
        ["--context", "x", "compose", "-f", "a.yml", "config", "--services"],
        ["compose", "-f", "a.yml", "config", "--services"],
    ]
    # the one-off container is still labelled when the services cannot be listed
    assert relabel(run, LABELS, lambda argv: None, lambda names: "/never") == [
        "compose",
        "-f",
        "a.yml",
        "run",
        *FLAGS,
        "main",
        "sh",
    ]


def test_relabel_runs_unlabelled_when_the_services_cannot_be_listed():
    up = ["compose", "-f", "a.yaml", "up"]
    assert relabel(up, LABELS, lambda argv: None, lambda names: "/never") == up


def _fake_runtime(tmp_path: Path, name: str = "docker") -> tuple[Path, dict[str, str]]:
    bindir = tmp_path / "runtime-bin"
    bindir.mkdir(exist_ok=True)
    exe = bindir / name
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fake_runtime.py"}" "$@"\n')
    exe.chmod(0o755)
    env = {
        "PATH": f"{bindir}{os.pathsep}{os.environ.get('PATH', os.defpath)}",
        "FAKE_RUNTIME_STATE": str(tmp_path / "containers.json"),
        "FAKE_RUNTIME_LOG": str(tmp_path / "runtime.log"),
        "FAKE_RUNTIME_SERVICES": "main,db",
    }
    return exe, env


def _containers(env: dict[str, str]) -> dict[str, dict[str, str]]:
    path = Path(env["FAKE_RUNTIME_STATE"])
    return json.loads(path.read_text()) if path.exists() else {}


def test_the_shim_labels_containers_and_the_reaper_removes_them(tmp_path, monkeypatch):
    exe, env = _fake_runtime(tmp_path)
    labels = {"nacra.trial": "tr_x", "nacra.attempt": "1"}
    path = install_runtime_shims(tmp_path / "work", env["PATH"], labels)
    assert path.split(os.pathsep)[0] == str(tmp_path / "work" / ".nacra-runtime" / "bin")
    env["PATH"] = path
    compose = tmp_path / "compose.json"
    compose.write_text(json.dumps({"services": {"main": {"image": "i"}, "db": {"image": "d"}}}))
    run = lambda *argv: subprocess.run(["docker", *argv], env=env, check=True, capture_output=True)  # noqa: E731
    run("run", "-d", "img")
    run("compose", "-p", "proj", "-f", str(compose), "up", "-d")
    run("compose", "-p", "proj", "-f", str(compose), "exec", "-T", "main", "true")
    found = _containers(env)
    assert len(found) == 3 and all(
        c["nacra.trial"] == "tr_x" and c["nacra.attempt"] == "1" for c in found.values()
    )
    log = [json.loads(line) for line in Path(env["FAKE_RUNTIME_LOG"]).read_text().splitlines()]
    assert ["compose", "-p", "proj", "-f", str(compose), "exec", "-T", "main", "true"] in log  # as sent
    for key in ("FAKE_RUNTIME_STATE", "FAKE_RUNTIME_LOG"):
        monkeypatch.setenv(key, env[key])
    reaper = ContainerReaper([str(exe)])
    assert sorted(reaper.remove_labelled("tr_x")) == sorted(found)
    assert _containers(env) == {}


def test_no_runtime_on_the_path_installs_nothing(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    assert install_runtime_shims(tmp_path / "work", str(empty), {"nacra.trial": "tr_x"}) == str(empty)


def test_a_label_that_is_not_plain_text_is_refused(tmp_path):
    from nacra.adapters.base import AdapterError

    with pytest.raises(AdapterError, match="is not plain"):
        install_runtime_shims(tmp_path, os.defpath, {"nacra.trial": "x'; rm -rf /"})


@pytest.mark.parametrize("label", [True, False])
def test_containers_harbor_starts_carry_the_trial_label(
    tmp_path, make_trial, make_params, fake_harbor, base_env, label
):
    """A6: the containers a Harbor trial starts through the runtime's CLI carry nacra.trial, so
    ContainerReaper finds them; harness.options.label_containers: false turns the shim off."""
    from nacra.adapters.harbor import HarborAdapter
    from nacra.core.adapter_rpc import CollectParams, RunParams

    _, runtime_env = _fake_runtime(tmp_path)
    env = {**base_env, **runtime_env}
    options = {"agent_kwargs": {"mode": "containers"}, "label_containers": label}
    trial = make_trial(kind="harbor", version="0.27.0", agent="terminus-2", options=options)
    params = make_params(trial)
    adapter = HarborAdapter(
        adapters_dir=tmp_path / "home" / "adapters", harbor_executable=str(fake_harbor), base_env=env
    )
    try:
        adapter.prepare(params)
        run = adapter.run(RunParams(timeout_s=30))
        collected = adapter.collect(CollectParams(output_dir=params.output_dir))
    finally:
        adapter.close()
    assert run.exit_code == 0 and collected.outcome.passed is True
    found = _containers(runtime_env)
    assert len(found) == 3  # the docker run and the compose project's two services
    if label:
        assert all(c.get("nacra.trial") == trial.id for c in found.values())
    else:
        assert not any("nacra.trial" in c for c in found.values())


def test_label_containers_must_be_a_boolean(tmp_path, make_trial, make_params, fake_harbor, base_env):
    from nacra.adapters.base import AdapterError
    from nacra.adapters.harbor import HarborAdapter

    trial = make_trial(
        kind="harbor", version="0.27.0", agent="terminus-2", options={"label_containers": "no"}
    )
    adapter = HarborAdapter(
        adapters_dir=tmp_path / "home" / "adapters", harbor_executable=str(fake_harbor), base_env=base_env
    )
    with pytest.raises(AdapterError, match="label_containers must be a boolean"):
        adapter.prepare(make_params(trial))


@pytest.mark.parametrize(
    "head",
    [
        ["--remote"],
        ["-r"],
        ["--remote=true"],
        ["--url", "unix:///s"],
        ["--url=ssh://u@h/run/podman.sock", "--identity", "/k"],
        ["--root", "/r", "--runroot", "/rr", "--storage-driver", "overlay"],
        ["--connection", "dev", "--syslog"],
        ["-c", "dev"],
        ["-cdev"],
        ["-Hunix:///s"],
        ["-Htcp://h:2375", "-D"],
        ["--cgroup-manager=cgroupfs", "--events-backend", "file", "--tmpdir", "/t"],
        ["--network-cmd-path", "/bin/slirp", "--module", "m.conf", "--ssh", "native"],
        ["--log-level", "debug", "--runtime", "crun"],
    ],
)
def test_relabel_skips_podman_globals_and_attached_short_values(head):
    """Round 11 (C16): ``podman --remote run img``, ``--url ... run`` and ``docker -Hunix:///s run``
    ran unlabelled (Docker's global options only, no attached short values)."""
    assert relabel([*head, "run", "img"], LABELS, _never, lambda names: "/never") == [
        *head,
        "run",
        *FLAGS,
        "img",
    ]


def test_relabel_still_fails_open_on_an_unknown_short_option():
    args = ["-Zx", "run", "img"]
    assert relabel(args, LABELS, _never, lambda names: "/never") == args
