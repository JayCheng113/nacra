from __future__ import annotations

import base64
import json
import stat
import subprocess
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nacra.core.errors import Conflict, LeaseLost, PolicyDenied
from nacra.core.interfaces import CredentialBroker
from nacra.core.models import CredentialLease, CredentialRef, CredentialSource, LeaseKind, ProviderKind
from nacra.worker.credentials import (
    CredentialUnavailable,
    KeyringReader,
    LocalCredentialBroker,
    identity_claims,
)

KEY = "sk-test-FAKE-broker-0123456789"


def _lease(
    builders,
    ref: CredentialRef | None,
    *,
    owner="alice",
    account="acct",
    slot=0,
    identity=None,
    expires_in: float = 75,
    provider=ProviderKind.ANTHROPIC_API,
    max_concurrency: int = 1,
) -> CredentialLease:
    lease = builders["lease"](f"account:{account}#{slot}", LeaseKind.ACCOUNT, now=datetime.now(UTC))
    lease = lease.model_copy(update={"expires_at": datetime.now(UTC) + timedelta(seconds=expires_in)})
    return CredentialLease(
        lease=lease,
        account=account,
        owner=owner,
        provider=provider,
        credential=ref,
        identity=identity,
        max_concurrency=max_concurrency,
    )


def _jwt(claims: dict) -> str:
    def enc(obj):
        return base64.urlsafe_b64encode(json.dumps(obj).encode()).rstrip(b"=").decode()

    return f"{enc({'alg': 'none'})}.{enc(claims)}.{'s' * 16}"


@pytest.fixture
def broker(tmp_path) -> LocalCredentialBroker:
    return LocalCredentialBroker(base_dir=tmp_path / "tmpfs", environ={"SRC_KEY": KEY})


@pytest.fixture
def trial(builders):
    return builders["trial"](command=["true"])


def test_env_credential_stays_in_memory(tmp_path, broker, builders, trial):
    assert isinstance(broker, CredentialBroker)
    ref = CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_env="ANTHROPIC_API_KEY")
    spool = tmp_path / "spool"
    with broker.materialize(trial, [_lease(builders, ref)], spool) as creds:
        assert creds[0].env == ["ANTHROPIC_API_KEY"] and creds[0].files == [] and creds[0].home is None
        assert broker.environment() == {"ANTHROPIC_API_KEY": KEY}
        assert [c.value.get_secret_value() for c in broker.canaries()] == [KEY]
        assert KEY not in creds[0].model_dump_json() and KEY not in repr(broker.canaries())
    assert broker.environment() == {} and broker.canaries() == []
    assert not spool.exists()


def test_file_credential_is_read_only_in_a_private_dir(tmp_path, broker, builders, trial):
    src = tmp_path / "auth.json"
    src.write_text(json.dumps({"tokens": {"access_token": "sk-test-FAKE-access-abcdefghij", "id": "short"}}))
    ref = CredentialRef(source=CredentialSource.FILE, locator=str(src), inject_file=".codex/auth.json")
    spool = tmp_path / "spool"
    spool.mkdir()
    with broker.materialize(trial, [_lease(builders, ref, provider=ProviderKind.CODEX)], spool) as creds:
        path = Path(creds[0].files[0])
        home = Path(creds[0].home)
        assert path.read_text() == src.read_text()
        assert stat.S_IMODE(path.stat().st_mode) == 0o400
        assert stat.S_IMODE(home.stat().st_mode) == 0o500
        assert not home.is_relative_to(spool) and home.is_relative_to((tmp_path / "tmpfs").resolve())
        values = {c.value.get_secret_value() for c in broker.canaries()}
        assert "sk-test-FAKE-access-abcdefghij" in values and "short" not in values
    assert not home.exists()
    assert src.exists()  # the user's own file is untouched


def test_file_into_env_and_env_into_file(tmp_path, broker, builders, trial):
    src = tmp_path / "token.txt"
    src.write_text(KEY + "\n")
    leases = [
        _lease(
            builders,
            CredentialRef(
                source=CredentialSource.FILE, locator=str(src), inject_env="CLAUDE_CODE_OAUTH_TOKEN"
            ),
            account="a1",
            provider=ProviderKind.CLAUDE_CODE,
        ),
        _lease(
            builders,
            CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_file="key.txt"),
            account="a2",
        ),
    ]
    with broker.materialize(trial, leases, tmp_path / "spool") as creds:
        assert broker.environment() == {"CLAUDE_CODE_OAUTH_TOKEN": KEY}
        assert Path(creds[1].files[0]).read_text() == KEY


def test_endpoint_without_credential(tmp_path, broker, builders, trial):
    lease = _lease(builders, None, provider=ProviderKind.OPENAI_COMPATIBLE)
    lease = lease.model_copy(update={"base_url": "http://127.0.0.1:8000/v1"})
    with broker.materialize(trial, [lease], tmp_path / "s") as creds:
        assert creds[0].base_url == "http://127.0.0.1:8000/v1" and creds[0].env == []


def test_another_users_account_is_refused(tmp_path, broker, builders, trial):
    ref = CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_env="ANTHROPIC_API_KEY")
    with (
        pytest.raises(PolicyDenied) as exc,
        broker.materialize(trial, [_lease(builders, ref, owner="bob")], tmp_path),
    ):
        pass
    assert exc.value.rule == "core.account.owner"
    assert KEY not in str(exc.value.to_dict())


def test_expired_or_mismatched_leases(tmp_path, broker, builders, trial):
    ref = CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_env="ANTHROPIC_API_KEY")
    with (
        pytest.raises(LeaseLost),
        broker.materialize(trial, [_lease(builders, ref, expires_in=-1)], tmp_path),
    ):
        pass
    bad = _lease(builders, ref)
    bad = bad.model_copy(update={"lease": bad.lease.model_copy(update={"resource": "account:other#0"})})
    with pytest.raises(Exception, match="does not name"), broker.materialize(trial, [bad], tmp_path):
        pass


def test_missing_credentials_are_unavailable(tmp_path, broker, builders, trial):
    ref = CredentialRef(source=CredentialSource.ENV, locator="NOT_SET", inject_env="X_KEY")
    with pytest.raises(CredentialUnavailable), broker.materialize(trial, [_lease(builders, ref)], tmp_path):
        pass
    ref = CredentialRef(
        source=CredentialSource.FILE, locator=str(tmp_path / "nope.json"), inject_file="a.json"
    )
    with pytest.raises(CredentialUnavailable), broker.materialize(trial, [_lease(builders, ref)], tmp_path):
        pass


def test_slots_and_local_concurrency(tmp_path, builders, trial):
    broker = LocalCredentialBroker(
        base_dir=tmp_path / "t", environ={"SRC_KEY": KEY}, max_concurrency={"acct": 1}
    )
    ref = CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_env="ANTHROPIC_API_KEY")
    entered, release = threading.Event(), threading.Event()

    def hold():
        with broker.materialize(trial, [_lease(builders, ref, slot=0)], tmp_path / "a"):
            entered.set()
            release.wait(10)

    t = threading.Thread(target=hold)
    t.start()
    assert entered.wait(10)
    try:
        with (
            pytest.raises(Conflict),
            broker.materialize(trial, [_lease(builders, ref, slot=0)], tmp_path / "b"),
        ):
            pass  # same slot twice
        with (
            pytest.raises(Conflict),
            broker.materialize(trial, [_lease(builders, ref, slot=1)], tmp_path / "c"),
        ):
            pass  # over the user's cap of 1 for this account
        # the other thread sees only its own context
        assert broker.environment() == {}
    finally:
        release.set()
        t.join()
    with broker.materialize(trial, [_lease(builders, ref, slot=1)], tmp_path / "d"):
        assert broker.environment() == {"ANTHROPIC_API_KEY": KEY}


def test_the_users_account_cap_from_the_lease_is_enforced_locally(tmp_path, builders, trial):
    broker = LocalCredentialBroker(base_dir=tmp_path / "t", environ={"SRC_KEY": KEY})  # no local cap
    ref = CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_env="ANTHROPIC_API_KEY")
    held, release = threading.Semaphore(0), threading.Event()

    def hold(slot: int) -> None:
        lease = _lease(builders, ref, slot=slot, max_concurrency=2)
        with broker.materialize(trial, [lease], tmp_path / f"h{slot}"):
            held.release()
            release.wait(10)

    threads = [threading.Thread(target=hold, args=(slot,)) for slot in (0, 1)]
    for t in threads:
        t.start()
    try:
        assert held.acquire(timeout=10) and held.acquire(timeout=10)
        with (
            pytest.raises(Conflict),
            broker.materialize(trial, [_lease(builders, ref, slot=2, max_concurrency=2)], tmp_path / "c"),
        ):
            pass  # a third slot is over the user's own max_concurrency of 2
    finally:
        release.set()
        for t in threads:
            t.join()


def test_writeback_compare_and_swap(tmp_path, broker, builders, trial):
    src = tmp_path / "creds.json"
    src.write_text('{"refresh": "old-token-value-123456"}')
    src.chmod(0o600)
    ref = CredentialRef(source=CredentialSource.FILE, locator=str(src), inject_file="c.json", writeback=True)
    with broker.materialize(trial, [_lease(builders, ref)], tmp_path / "s") as creds:
        path = Path(creds[0].files[0])
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        path.write_text('{"refresh": "new-token-value-654321"}')  # the harness refreshed its token
    assert src.read_text() == '{"refresh": "new-token-value-654321"}'
    assert stat.S_IMODE(src.stat().st_mode) == 0o600
    assert broker.last_writeback[0].status == "written"

    # The source changed while the trial ran (another process refreshed it): the trial's copy is not
    # written back over it.
    with broker.materialize(trial, [_lease(builders, ref)], tmp_path / "s") as creds:
        Path(creds[0].files[0]).write_text('{"refresh": "ours-000000000000"}')
        src.write_text('{"refresh": "theirs-0000000000"}')
    assert src.read_text() == '{"refresh": "theirs-0000000000"}'
    assert broker.last_writeback[0].status == "skipped:source-changed"


def test_identity_check(tmp_path, builders, trial):
    token = _jwt({"email": "Alice@Example.org", "sub": "user-1"})
    broker = LocalCredentialBroker(base_dir=tmp_path / "t", environ={"SRC_KEY": token})
    ref = CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_env="CLAUDE_CODE_OAUTH_TOKEN")
    with broker.materialize(trial, [_lease(builders, ref, identity="alice@example.org")], tmp_path / "s"):
        pass  # the exposed claim matches the expected identity (case-insensitively)
    with (
        pytest.raises(PolicyDenied) as exc,
        broker.materialize(trial, [_lease(builders, ref, identity="carol@example.org")], tmp_path / "s"),
    ):
        pass
    assert exc.value.rule == "core.account.identity"
    assert identity_claims(json.dumps({"account": {"email_address": "x@y.z"}})) == {"x@y.z"}
    assert identity_claims("opaque-token-without-claims") == set()


def test_keyring_reader_uses_the_platform_tool():
    calls = []

    def runner(argv, **_):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=KEY + "\n", stderr="")

    assert KeyringReader(runner=runner, platform="linux").read("nacra/my-key") == KEY
    assert calls[-1] == ["secret-tool", "lookup", "service", "nacra", "username", "my-key"]
    KeyringReader(runner=runner, platform="darwin").read("nacra/my-key")
    assert calls[-1][:2] == ["security", "find-generic-password"]
    with pytest.raises(CredentialUnavailable):
        KeyringReader(runner=runner, platform="linux").read("no-slash")
    with pytest.raises(CredentialUnavailable):
        KeyringReader(runner=runner, platform="win32").read("a/b")


def test_keyring_source_in_a_lease(tmp_path, builders, trial):
    def runner(argv, **_):
        return subprocess.CompletedProcess(argv, 0, stdout=KEY, stderr="")

    broker = LocalCredentialBroker(
        base_dir=tmp_path / "t", keyring=KeyringReader(runner=runner, platform="linux")
    )
    ref = CredentialRef(
        source=CredentialSource.KEYRING, locator="nacra/my-key", inject_env="OPENROUTER_API_KEY"
    )
    with broker.materialize(trial, [_lease(builders, ref, provider=ProviderKind.OPENROUTER)], tmp_path / "s"):
        assert broker.environment() == {"OPENROUTER_API_KEY": KEY}


def _file_ref(tmp_path: Path) -> CredentialRef:
    src = tmp_path / "login.json"
    src.write_text(json.dumps({"oauth": {"accessToken": "sk-test-FAKE-login-0123456789abcdef"}}))
    return CredentialRef(source=CredentialSource.FILE, locator=str(src), inject_file="conf/login.json")


def test_homes_live_in_the_workers_namespace_and_are_recorded(tmp_path, builders, trial):
    base = tmp_path / "tmpfs"
    broker = LocalCredentialBroker(base_dir=base, namespace="nacra-cred-test-1")
    trial_dir = tmp_path / "work" / "trials" / trial.id / "a1"
    trial_dir.mkdir(parents=True)
    with broker.materialize(trial, [_lease(builders, _file_ref(tmp_path))], trial_dir) as creds:
        home = Path(creds[0].home)
        assert home.parent == base.resolve() / "nacra-cred-test-1"
        assert stat.S_IMODE(home.parent.stat().st_mode) == 0o700
        assert (trial_dir / "cred_home").read_text().strip() == str(home)
    assert not home.exists() and not (trial_dir / "cred_home").exists()
    assert not (base / "nacra-cred-test-1").exists()  # removed once empty


def test_sweep_wipes_homes_a_crash_left_and_nothing_else(tmp_path, builders, trial):
    base = tmp_path / "tmpfs"
    broker = LocalCredentialBroker(base_dir=base, namespace="nacra-cred-test-1")
    trial_dir = tmp_path / "work" / "trials" / trial.id / "a1"
    trial_dir.mkdir(parents=True)
    crashed = broker.materialize(trial, [_lease(builders, _file_ref(tmp_path))], trial_dir)
    home = Path(crashed.__enter__()[0].home)  # the worker dies here: the finally never runs
    leftover = home / "conf" / "login.json"
    assert leftover.is_file()
    other = base / "nacra-cred-other-worker" / "tr_x-abc"  # another worker's namespace
    other.mkdir(parents=True)
    (other / "f").write_text("not ours")

    restarted = LocalCredentialBroker(base_dir=base, namespace="nacra-cred-test-1")
    wiped = restarted.sweep_stale([trial_dir / "cred_home"])

    assert home in wiped and not home.exists()
    assert not (base / "nacra-cred-test-1").exists()
    assert (other / "f").read_text() == "not ours"


def test_sweep_ignores_records_that_do_not_name_a_credential_home(tmp_path):
    victim = tmp_path / "important"
    victim.mkdir()
    (victim / "data").write_text("keep")
    record = tmp_path / "cred_home"
    record.write_text(str(victim))
    broker = LocalCredentialBroker(base_dir=tmp_path / "tmpfs", namespace="nacra-cred-test-1")
    assert broker.sweep_stale([record]) == []
    assert (victim / "data").read_text() == "keep"


def test_canaries_all_adds_the_values_of_trials_that_ran_alongside(tmp_path, broker, builders):
    """Trials of one OS user can read each other's /proc/<pid>/environ: a trial is scrubbed against
    the credentials of every trial this broker materialized while it ran, not only its own (R3 C10)."""
    ref = CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_env="ANTHROPIC_API_KEY")
    holder_in, holder_out, reader_done = threading.Event(), threading.Event(), threading.Event()
    seen: dict[str, list[tuple[str, str]]] = {}

    def holder() -> None:
        trial = builders["trial"](command=["true"])
        with broker.materialize(trial, [_lease(builders, ref)], tmp_path / "holder"):
            holder_in.set()
            reader_done.wait(10)
            seen["holder"] = [(c.name, c.value.get_secret_value()) for c in broker.canaries_all()]
        holder_out.set()

    thread = threading.Thread(target=holder)
    reader = builders["trial"](command=["true"])
    with broker.materialize(reader, [], tmp_path / "reader"):  # leases no account of its own
        thread.start()
        assert holder_in.wait(10)
        assert broker.canaries() == []
        reader_done.set()
        assert holder_out.wait(10)  # the holder is gone; what it held still counts for this trial
        names = [(c.name, c.value.get_secret_value()) for c in broker.canaries_all()]
    thread.join(10)
    assert names == [("other-trial:account:acct:env", KEY)]
    assert seen["holder"] == [("account:acct:env", KEY)]  # the holder's own, nothing from the reader
    assert KEY not in repr(names[0][0])
    later = builders["trial"](command=["true"])
    with broker.materialize(later, [], tmp_path / "later"):  # opened after the holder ended
        assert broker.canaries_all() == []
    assert broker._live == []


def test_canaries_all_of_two_trials_on_one_account_name_each_value_once(tmp_path, broker, builders):
    ref = CredentialRef(source=CredentialSource.ENV, locator="SRC_KEY", inject_env="ANTHROPIC_API_KEY")
    first_in, second_done = threading.Event(), threading.Event()

    def first() -> None:
        trial = builders["trial"](command=["true"])
        with broker.materialize(trial, [_lease(builders, ref, slot=0, max_concurrency=2)], tmp_path / "a"):
            first_in.set()
            second_done.wait(10)

    thread = threading.Thread(target=first)
    thread.start()
    assert first_in.wait(10)
    second = builders["trial"](command=["true"])
    with broker.materialize(second, [_lease(builders, ref, slot=1, max_concurrency=2)], tmp_path / "b"):
        assert [c.name for c in broker.canaries_all()] == ["account:acct:env"]  # its own, once
    second_done.set()
    thread.join(10)
