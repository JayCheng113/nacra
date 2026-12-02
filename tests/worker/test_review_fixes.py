"""Regression tests for reviewed worker findings: the worker's token against same-user trials, accounts
of other users, refreshed credentials as canaries, the command allowlist and task symlinks."""

from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import sys
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nacra.core.errors import InvalidRequest, PolicyDenied
from nacra.core.models import (
    ClassKind,
    CredentialLease,
    CredentialRef,
    CredentialSource,
    LeaseKind,
    Principal,
    ProviderKind,
    Role,
)
from nacra.store.scrub import CanaryScrubber
from nacra.worker.credentials import LocalCredentialBroker
from nacra.worker.staging import extract_task_archive

PY = sys.executable
AGENT = [PY, "agent.py"]

CHILD_READS_PARENT = (
    "import os\n"
    "try:\n"
    "    data = open(f'/proc/{os.getppid()}/environ', 'rb').read()\n"
    "    print('READ', b'yhr_FAKE' in data)\n"
    "except PermissionError:\n"
    "    print('DENIED')\n"
)
PARENT = (
    "import subprocess, sys\n"
    "from nacra.worker.main import harden_process\n"
    "ok = harden_process() if sys.argv[1] == 'harden' else None\n"
    "child = subprocess.run([sys.executable, '-c', sys.argv[2]], capture_output=True, text=True)\n"
    "print(ok, child.stdout.strip())\n"
)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc and PR_SET_DUMPABLE are Linux")
def test_a_hardened_worker_hides_its_environment_from_its_trials() -> None:
    env = {**os.environ, "NACRA_TOKEN": "yhr_FAKE_hardening_check_0123456789abcdef"}

    def run(mode: str) -> str:
        out = subprocess.run(
            [PY, "-c", PARENT, mode, CHILD_READS_PARENT], env=env, capture_output=True, text=True, timeout=60
        )
        assert out.returncode == 0, out.stderr
        return out.stdout.strip()

    assert run("plain") == "None READ True"  # what a trial could do before
    assert run("harden") == "True DENIED"


def test_the_worker_drops_its_token_from_the_environment(monkeypatch, config, caplog) -> None:
    from nacra.worker.main import _protect_token

    monkeypatch.setenv("NACRA_TOKEN", "yhr_FAKE_env_token_0123456789abcdef")
    _protect_token(config)
    assert "NACRA_TOKEN" not in os.environ
    assert "--token-file" in caplog.text


def _env_lease(builders, *, owner: str = "alice") -> CredentialLease:
    lease = builders["lease"]("account:acct#0", LeaseKind.ACCOUNT, now=datetime.now(UTC))
    return CredentialLease(
        lease=lease.model_copy(update={"expires_at": datetime.now(UTC) + timedelta(seconds=75)}),
        account="acct",
        owner=owner,
        provider=ProviderKind.ANTHROPIC_API,
        credential=CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_env="API_KEY"),
    )


def test_the_broker_refuses_accounts_of_another_user_than_the_workers(tmp_path, builders) -> None:
    broker = LocalCredentialBroker(base_dir=tmp_path / "t", environ={"SRC_KEY": "sk-test-FAKE-bobs-own-0123"})
    broker.worker_user = "bob"
    trial = builders["trial"](command=["true"])  # launched by alice, with alice's account
    with (
        pytest.raises(PolicyDenied) as err,
        broker.materialize(trial, [_env_lease(builders)], tmp_path / "s"),
    ):
        pass
    assert err.value.rule == "core.account.owner" and "bob" in err.value.message
    broker.worker_user = "alice"
    with broker.materialize(trial, [_env_lease(builders)], tmp_path / "s") as creds:
        assert creds[0].env == ["API_KEY"]


def test_the_worker_learns_its_user_when_it_registers(
    tmp_path, api, scrubber, bundler, worker_environ
) -> None:
    from nacra.adapters.factory import DefaultAdapterFactory
    from nacra.worker.facts import LocalHostProbe
    from nacra.worker.loop import Worker, WorkerOptions

    worker = Worker(
        api,
        options=WorkerOptions(work_dir=tmp_path / "work", name="test-host", probe_samples=1),
        probe=LocalHostProbe("test-host", runtimes=(), fsync_rounds=2, write_bytes=0),
        broker=LocalCredentialBroker(base_dir=tmp_path / "creds", environ=worker_environ),
        adapters=DefaultAdapterFactory(tmp_path / "adapters", environ=worker_environ),
        scrubber=scrubber,
        bundler=bundler,
    )
    original = api.register_host

    def register(facts, op_id, slots=1, labels=None, accepts=()):  # type: ignore[no-untyped-def]
        mutation = original(facts, op_id, slots, labels, accepts)
        api.host = mutation.result.model_copy(
            update={"registered_by": Principal(user="bob", role=Role.WORKER)}
        )
        return mutation.model_copy(update={"result": api.host})

    api.register_host = register
    try:
        worker.start()
        assert worker.broker.worker_user == "bob"
    finally:
        worker.close()


def _jwt(claims: dict) -> str:
    def seg(obj: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()

    return f"{seg({'alg': 'none'})}.{seg(claims)}.c2lnbmF0dXJlLWZha2U"


def test_a_credential_refreshed_during_the_trial_is_a_canary_too(tmp_path, builders) -> None:
    broker = LocalCredentialBroker(base_dir=tmp_path / "tmpfs", environ={})
    old, new = _jwt({"email": "a@example.invalid", "v": 1}), _jwt({"email": "a@example.invalid", "v": 2})
    src = tmp_path / "auth.json"
    src.write_text(json.dumps({"tokens": {"access_token": old}}))
    src.chmod(0o600)
    ref = CredentialRef(
        source=CredentialSource.FILE, locator=str(src), inject_file="auth.json", writeback=True
    )
    lease = _env_lease(builders).model_copy(update={"credential": ref})
    trial = builders["trial"](command=["true"])
    spool = tmp_path / "spool"
    (spool / "output").mkdir(parents=True)
    with broker.materialize(trial, [lease], tmp_path / "t") as creds:
        before = broker.canaries()
        Path(creds[0].files[0]).write_text(json.dumps({"tokens": {"access_token": new}}))  # rotated
        (spool / "output" / "debug.log").write_text("using " + new)  # ...and logged by the harness
        after = broker.canaries()  # what the worker loop takes once the adapter finished
    assert broker.last_writeback[0].status == "written"
    assert not CanaryScrubber().scan(spool, before).findings  # the old snapshot would miss it
    report = CanaryScrubber().scan(spool, after)
    assert not report.clean and any(":refreshed" in f.rule for f in report.findings)


def test_command_trials_need_the_program_on_the_workers_allowlist(
    tmp_path, api, builders, scrubber, bundler, worker_environ, config
) -> None:
    from nacra.worker import run_worker

    cfg = config.model_copy(update={"worker": config.worker.model_copy(update={"work_dir": tmp_path / "w"})})
    assert cfg.worker.command_allow == []  # the default: no command trial runs
    api.queue.append(builders["assignment"](builders["trial"](command=["bash", "-c", "echo hi"])))
    run_worker(
        cfg,
        api,
        scrubber=scrubber,
        bundler=bundler,
        environ=worker_environ,
        max_trials=1,
        container_runtimes=(),
        harden=False,
    )
    cls = api.last("release_trial")["classification"]
    assert (cls.kind, cls.reason, cls.retryable) == (ClassKind.INFRA, "command-not-allowed", False)
    assert "commit_trial" not in api.names()


def _tar(links: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for d in ("a", "a/b", "a/b/c"):
            info = tarfile.TarInfo(d)
            info.type = tarfile.DIRTYPE
            tar.addfile(info)
        info = tarfile.TarInfo("instruction.md")
        info.size = 1
        tar.addfile(info, io.BytesIO(b"x"))
        for path, target in links.items():
            info = tarfile.TarInfo(path)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tar.addfile(info)
    return buf.getvalue()


def test_staging_resolves_symlinks_through_the_tasks_other_links(tmp_path) -> None:
    # each target looks fine lexically, but y climbs out through l (three levels above the task)
    escape = {"a/b/c/l": "../../..", "y": "a/b/c/l/../../.."}
    dest = tmp_path / "w" / "trials" / "tr_x" / "a1" / "task"
    with pytest.raises(InvalidRequest, match="outside the task"):
        extract_task_archive(_tar(escape), dest)
    inside = {"a/b/c/l": "../../..", "y": "a/b/c/l/instruction.md"}
    fine = tmp_path / "ok" / "task"
    extract_task_archive(_tar(inside), fine)
    assert (fine / "y").resolve() == (fine / "instruction.md").resolve()
