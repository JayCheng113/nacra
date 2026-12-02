"""Bring-your-own credential leases (:class:`LocalCredentialBroker`, implements ``CredentialBroker``).

A trial that needs one of the launching user's accounts gets a :class:`CredentialLease`: the
account's :class:`CredentialRef` says where *on this worker host* the user's own credential lives
(an environment variable of the worker, a file, or an OS keychain item) and how to present it to
the trial (an environment variable and/or a file in the trial's credential home).

For one trial, and only for the duration of ``materialize(...)``:

* every lease is checked first: it must be an account lease, unexpired, owned by the user who
  launched the trial and by the user this worker runs as (rule ``core.account.owner``: the
  credential is resolved from this host, so it is the worker user's own), not already in use on this
  worker, within the user's per-account concurrency, and, when the account records an expected
  identity and the credential exposes one (a JWT claim or a JSON field), for that identity
  (``core.account.identity``);
* file credentials are written read-only (0400; 0600 with ``writeback``) into a fresh 0700
  directory on a tmpfs (``$XDG_RUNTIME_DIR`` or ``/dev/shm``; a 0700 temp dir elsewhere), never
  inside the trial spool. With a ``namespace`` (the worker passes one per work dir) these homes
  live in a 0700 ``<base>/<namespace>/`` directory of their own, and each home's path is recorded in
  ``<trial dir>/cred_home`` before any value is written, so :meth:`LocalCredentialBroker.sweep_stale`
  can wipe what a crashed worker left behind;
* environment credentials stay in memory; :meth:`LocalCredentialBroker.environment` hands them to
  whoever starts the trial's child process;
* :meth:`LocalCredentialBroker.canaries` returns every value (and long token-like strings inside
  JSON credential files) for the bundle scrubber. Each call re-reads the materialized files, so a
  value the harness refreshed during the trial (an OAuth access or refresh token rotated in a
  ``writeback`` file) is a canary too; call it again after the adapter finished.
  :meth:`LocalCredentialBroker.canaries_all` adds the canaries of every other trial whose
  credentials this broker materialized while the calling trial's context was open: trials that run
  as one OS user can read each other's environment (``/proc/<pid>/environ``) and credential files,
  so a value one trial copies from another quarantines the copier too. Trials of other worker
  processes are not covered; only a sandbox (``worker.command_sandbox``) or separate OS users keep
  trials from reading each other.

On exit a refreshed ``writeback`` file is copied back to its source with compare-and-swap (only if
the source still has the bytes that were read), then every file is overwritten and removed and the
in-memory values are dropped. Values are never logged, never put in exceptions and never sent
over RPC.
"""

from __future__ import annotations

import base64
import contextlib
import json
import logging
import os
import re
import stat
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from nacra.core.adapter_rpc import MaterializedCredential
from nacra.core.clock import Clock, SystemClock
from nacra.core.errors import Conflict, InvalidRequest, LeaseLost, PolicyDenied
from nacra.core.ids import digest_bytes
from nacra.core.models import CredentialLease, CredentialRef, CredentialSource, LeaseKind, Trial
from nacra.core.secrets import Canary

__all__ = [
    "CRED_HOME_RECORD",
    "CredentialUnavailable",
    "KeyringReader",
    "LocalCredentialBroker",
    "WritebackResult",
    "identity_claims",
]

log = logging.getLogger("nacra.worker.credentials")

_ACCOUNT_RESOURCE = re.compile(r"^account:(?P<name>[A-Za-z0-9][A-Za-z0-9._-]{0,127})#(?P<slot>\d+)$")
_JWT = re.compile(r"^[A-Za-z0-9_-]{8,}\.([A-Za-z0-9_-]{8,})\.[A-Za-z0-9_-]{8,}$")
_IDENTITY_KEYS = frozenset(
    {
        "email",
        "emailaddress",
        "email_address",
        "account_id",
        "accountid",
        "accountuuid",
        "user_id",
        "userid",
        "sub",
    }
)
_MIN_CANARY = 8
_MIN_JSON_CANARY = 16
_HOME_PREFIX = "nacra-cred-"
CRED_HOME_RECORD = "cred_home"
"""File in the trial dir that names the attempt's credential home (a path, never a value)."""

Runner = Callable[..., subprocess.CompletedProcess[str]]


class CredentialUnavailable(InvalidRequest):
    """The referenced credential does not exist on this host (missing variable, file or item)."""


# ------------------------------------------------------------------------------------ keyring


class KeyringReader:
    """Reads ``service/item`` from the OS keychain through its standard command-line tool.

    Linux: ``secret-tool lookup service <service> username <item>`` (the attribute layout the
    Python ``keyring`` package uses); macOS: ``security find-generic-password -s <service>
    -a <item> -w``.
    """

    def __init__(self, *, runner: Runner = subprocess.run, platform: str | None = None) -> None:
        self._run = runner
        self.platform = platform or sys.platform

    def read(self, locator: str) -> str:
        service, sep, item = locator.partition("/")
        if not sep or not service or not item:
            raise CredentialUnavailable(f"keyring locator must be 'service/item', got {locator!r}")
        if self.platform == "darwin":
            argv = ["security", "find-generic-password", "-s", service, "-a", item, "-w"]
        elif self.platform.startswith("linux"):
            argv = ["secret-tool", "lookup", "service", service, "username", item]
        else:
            raise CredentialUnavailable(f"keyring credentials are not supported on {self.platform}")
        try:
            res = self._run(argv, capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise CredentialUnavailable(f"keyring tool {argv[0]!r} failed: {type(exc).__name__}") from exc
        value = (res.stdout or "").rstrip("\n")
        if res.returncode != 0 or not value:
            raise CredentialUnavailable(f"keyring item {locator!r} not found")
        return value


# ------------------------------------------------------------------------------- identities


def _b64url_json(segment: str) -> Any:
    padded = segment + "=" * (-len(segment) % 4)
    return json.loads(base64.urlsafe_b64decode(padded.encode("ascii")))


def _walk_identity(obj: Any, out: set[str], depth: int = 0) -> None:
    if depth > 6:
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            if isinstance(value, str) and str(key).lower() in _IDENTITY_KEYS and len(value) <= 320:
                out.add(value.strip().lower())
            elif isinstance(value, Mapping | list):
                _walk_identity(value, out, depth + 1)
    elif isinstance(obj, list):
        for value in obj[:100]:
            _walk_identity(value, out, depth + 1)


def identity_claims(value: str) -> set[str]:
    """Non-secret identity claims (lowercased) a credential exposes: JWT payload claims such as
    ``email``/``sub``, or such fields anywhere in a JSON credential file (including JWTs inside it).
    The signature is not verified; this only catches a credential copied from another account."""
    claims: set[str] = set()
    text = value.strip()
    m = _JWT.match(text)
    if m:
        with contextlib.suppress(ValueError, UnicodeDecodeError):
            _walk_identity(_b64url_json(m.group(1)), claims)
        return claims
    if text.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return claims
        _walk_identity(data, claims)
        for leaf in _json_strings(data):
            jm = _JWT.match(leaf)
            if jm:
                with contextlib.suppress(ValueError, UnicodeDecodeError):
                    _walk_identity(_b64url_json(jm.group(1)), claims)
    return claims


def _json_strings(obj: Any, depth: int = 0) -> Iterator[str]:
    if depth > 8:
        return
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, Mapping):
        for value in obj.values():
            yield from _json_strings(value, depth + 1)
    elif isinstance(obj, list):
        for value in obj[:1000]:
            yield from _json_strings(value, depth + 1)


# ---------------------------------------------------------------------------------- sessions


@dataclass
class _Writeback:
    source: Path
    materialized: Path
    original_digest: str


@dataclass(frozen=True)
class WritebackResult:
    """What happened to one ``writeback`` file at the end of a trial (no values)."""

    account: str
    path: str  # the source file
    status: str  # "unchanged" | "written" | "skipped:source-changed" | "skipped:empty" | "failed:<error>"


@dataclass
class _Session:
    trial: str
    resources: list[str]
    accounts: list[str]
    home: Path | None = None
    record: Path | None = None  # <trial dir>/cred_home naming ``home``
    env: dict[str, SecretStr] = field(default_factory=dict)
    canaries: list[Canary] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    writebacks: list[tuple[str, _Writeback]] = field(default_factory=list)
    watched: list[tuple[str, Path]] = field(default_factory=list)  # (account, materialized file)
    seen: set[str] = field(default_factory=set)  # digests of contents already canaried
    # canaries of other trials materialized on this broker while this context was open, keyed by
    # (name, digest of the value) so a value shared by several trials is kept once
    others: dict[tuple[str, str], Canary] = field(default_factory=dict)


def _canary_key(canary: Canary) -> tuple[str, str]:
    return canary.name, digest_bytes(canary.value.get_secret_value().encode("utf-8"))


def _default_base_dir() -> Path:
    """A tmpfs where possible: ``$XDG_RUNTIME_DIR`` (per-user 0700 tmpfs) or ``/dev/shm``."""
    xdg = os.environ.get("XDG_RUNTIME_DIR")
    candidates = [Path(xdg)] if xdg else []
    candidates.append(Path("/dev/shm"))  # noqa: S108 (a tmpfs; materialize makes a fresh 0700 dir in it)
    for cand in candidates:
        try:
            st = cand.stat()
        except OSError:
            continue
        if stat.S_ISDIR(st.st_mode) and os.access(cand, os.W_OK | os.X_OK) and _is_tmpfs(cand):
            return cand
    return Path(tempfile.gettempdir())


def _is_tmpfs(path: Path) -> bool:
    try:
        info = Path("/proc/self/mountinfo").read_text()
    except OSError:
        return False
    target = str(path.resolve())
    best, best_type = "", ""
    for line in info.splitlines():
        left, sep, right = line.partition(" - ")
        fields = left.split()
        if not sep or len(fields) < 5:
            continue
        mp = fields[4]
        if (target == mp or target.startswith(mp.rstrip("/") + "/")) and len(mp) >= len(best):
            best, best_type = mp, right.split()[0] if right.split() else ""
    return best_type in ("tmpfs", "ramfs")


def _wipe(path: Path) -> None:
    """Overwrite a file with zeros, then remove it (best effort; never raises)."""
    with contextlib.suppress(OSError):
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        size = path.stat().st_size
        with open(path, "r+b", buffering=0) as fh:
            fh.write(b"\0" * size)
            os.fsync(fh.fileno())
    with contextlib.suppress(OSError):
        path.unlink()


def _remove_tree(root: Path) -> None:
    if not root.exists():
        return
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        d = Path(dirpath)
        with contextlib.suppress(OSError):
            d.chmod(stat.S_IRWXU)
        for name in filenames:
            _wipe(d / name)
        for name in dirnames:
            with contextlib.suppress(OSError):
                (d / name).rmdir()
    with contextlib.suppress(OSError):
        root.chmod(stat.S_IRWXU)
        root.rmdir()


# ------------------------------------------------------------------------------------ broker


class LocalCredentialBroker:
    """Implements :class:`~nacra.core.interfaces.CredentialBroker` for one worker host.

    Thread-safe: each worker slot thread has its own current context, so :meth:`canaries` and
    :meth:`environment` refer to the trial the calling thread is running (:meth:`canaries_all` adds
    the other trials' canaries the calling trial may have read).
    """

    def __init__(
        self,
        *,
        base_dir: Path | None = None,
        environ: Mapping[str, str] | None = None,
        keyring: KeyringReader | None = None,
        clock: Clock | None = None,
        max_concurrency: Mapping[str, int] | None = None,
        worker_user: str | None = None,
        namespace: str | None = None,
    ) -> None:
        if namespace is not None and not re.fullmatch(r"nacra-cred-[A-Za-z0-9_.-]{1,64}", namespace):
            raise ValueError("a credential namespace looks like 'nacra-cred-<id>'")
        self.base_dir = base_dir
        self.namespace = namespace  # per-worker directory under the tmpfs base that holds the homes
        self.worker_user = worker_user  # the user whose worker token this process runs with
        self._environ = environ
        self._keyring = keyring or KeyringReader()
        self._clock = clock or SystemClock()
        self.max_concurrency = dict(max_concurrency or {})  # account -> local cap (defense in depth)
        self._local = threading.local()
        self._lock = threading.Lock()
        self._slots_in_use: set[str] = set()
        self._account_use: dict[str, int] = {}
        self._live: list[_Session] = []  # every open materialize context, of every slot thread
        self.last_writeback: list[WritebackResult] = []

    # -------------------------------------------------------------------------------- context
    def _stack(self) -> list[_Session]:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = []
            self._local.stack = stack
        return stack

    def _current(self) -> _Session | None:
        stack = self._stack()
        return stack[-1] if stack else None

    def canaries(self) -> list[Canary]:
        """Canaries for every value materialized in the calling thread's current context, including
        values the trial wrote into its materialized credential files since (refreshed tokens)."""
        session = self._current()
        if session is None:
            return []
        for account, path in session.watched:
            try:
                data = path.read_bytes()
            except OSError:
                continue
            digest = digest_bytes(data)
            if digest not in session.seen and data.strip():
                session.seen.add(digest)
                self._add_canaries(session, account, "file:refreshed", data)
        return list(session.canaries)

    def canaries_all(self) -> list[Canary]:
        """:meth:`canaries` plus the canaries of every other trial whose credentials this broker
        materialized while the calling thread's context was open (named ``other-trial:<name>``).

        Trials that run as the worker's OS user can read each other's ``/proc/<pid>/environ`` and
        credential files, so the bundle of a trial that leased no account is scrubbed against its
        siblings' values too. Scrub with this; keep :meth:`canaries` for what the trial itself holds."""
        own = self.canaries()
        session = self._current()
        if session is None:
            return own
        mine = {_canary_key(c)[1] for c in own}  # a sibling on the same account adds nothing new
        with self._lock:
            others = [
                Canary(name=f"other-trial:{c.name}", value=c.value)
                for key, c in session.others.items()
                if key[1] not in mine
            ]
        return own + others

    def _share(self, session: _Session, canaries: Sequence[Canary]) -> None:
        """Give ``canaries`` (just added to ``session``) to every other open context. Under the lock."""
        for other in self._live:
            if other is not session:
                for c in canaries:
                    other.others.setdefault(_canary_key(c), c)

    def environment(self) -> dict[str, str]:
        """``{name: value}`` of the environment credentials in the current context, for the child
        process only. Never log or persist the result."""
        session = self._current()
        if session is None:
            return {}
        return {k: v.get_secret_value() for k, v in session.env.items()}

    # ------------------------------------------------------------------------------- checks
    def _check(self, trial: Trial, leases: Sequence[CredentialLease]) -> None:
        now: datetime = self._clock.now()
        launcher = trial.launched_by.user
        seen: set[str] = set()
        for cl in leases:
            if cl.owner != launcher:
                raise PolicyDenied(
                    "core.account.owner",
                    "use one of your own accounts; credentials are never used across users",
                    f"account {cl.account!r} belongs to {cl.owner!r}, the trial was launched by {launcher!r}",
                )
            if self.worker_user is not None and cl.owner != self.worker_user:
                raise PolicyDenied(
                    "core.account.owner",
                    "run trials that use your accounts on a worker you registered yourself",
                    f"account {cl.account!r} belongs to {cl.owner!r}; "
                    f"this worker runs as {self.worker_user!r}",
                )
            lease = cl.lease
            if lease.kind is not LeaseKind.ACCOUNT:
                raise InvalidRequest(f"lease {lease.id} for account {cl.account!r} is not an account lease")
            m = _ACCOUNT_RESOURCE.match(lease.resource)
            if not m or m.group("name") != cl.account:
                raise InvalidRequest(
                    f"lease resource {lease.resource!r} does not name account {cl.account!r}"
                )
            if lease.expired(now):
                raise LeaseLost(lease.id, resource=lease.resource, epoch=lease.epoch)
            if lease.resource in seen:
                raise Conflict(f"account slot {lease.resource} leased twice to one trial")
            seen.add(lease.resource)

    def _reserve(self, leases: Sequence[CredentialLease]) -> None:
        with self._lock:
            busy = [cl.lease.resource for cl in leases if cl.lease.resource in self._slots_in_use]
            if busy:
                raise Conflict(f"account slot(s) {busy} already in use on this worker")
            wanted: dict[str, int] = {}
            user_caps: dict[str, int] = {}  # the user's Account.max_concurrency, carried by the lease
            for cl in leases:
                wanted[cl.account] = wanted.get(cl.account, 0) + 1
                user_caps[cl.account] = min(user_caps.get(cl.account, cl.max_concurrency), cl.max_concurrency)
            for account, n in wanted.items():
                caps = [
                    c for c in (self.max_concurrency.get(account), user_caps.get(account)) if c is not None
                ]
                cap = min(caps) if caps else None
                if cap is not None and self._account_use.get(account, 0) + n > cap:
                    raise Conflict(
                        f"account {account!r} is at its concurrency limit ({cap}) on this worker",
                        current=self._account_use.get(account, 0),
                        expected=cap,
                    )
            for cl in leases:
                self._slots_in_use.add(cl.lease.resource)
            for account, n in wanted.items():
                self._account_use[account] = self._account_use.get(account, 0) + n

    def _unreserve(self, leases: Sequence[CredentialLease]) -> None:
        with self._lock:
            for cl in leases:
                self._slots_in_use.discard(cl.lease.resource)
                left = self._account_use.get(cl.account, 0) - 1
                if left > 0:
                    self._account_use[cl.account] = left
                else:
                    self._account_use.pop(cl.account, None)

    # ------------------------------------------------------------------------------ resolve
    def _resolve(self, account: str, ref: CredentialRef) -> tuple[bytes, Path | None]:
        """The credential bytes (and the source file, for FILE sources)."""
        if ref.source is CredentialSource.ENV:
            environ = os.environ if self._environ is None else self._environ
            value = environ.get(ref.locator)
            if not value:
                raise CredentialUnavailable(
                    f"account {account!r}: variable {ref.locator} is not set on this worker"
                )
            return value.encode("utf-8"), None
        if ref.source is CredentialSource.FILE:
            path = Path(ref.locator).expanduser()
            try:
                data = path.read_bytes()
            except OSError as exc:
                raise CredentialUnavailable(
                    f"account {account!r}: credential file {str(path)!r} is unreadable ({type(exc).__name__})"
                ) from exc
            if not data.strip():
                raise CredentialUnavailable(f"account {account!r}: credential file {str(path)!r} is empty")
            return data, path
        return self._keyring.read(ref.locator).encode("utf-8"), None

    def _add_canaries(self, session: _Session, account: str, label: str, data: bytes) -> None:
        text = data.decode("utf-8", errors="replace")
        values = {text.strip()} if len(text.strip()) >= _MIN_CANARY else set()
        if text.lstrip().startswith("{"):
            with contextlib.suppress(json.JSONDecodeError):
                for leaf in _json_strings(json.loads(text)):
                    if len(leaf) >= _MIN_JSON_CANARY and not any(c.isspace() for c in leaf):
                        values.add(leaf)
        added = [
            Canary(name=f"account:{account}:{label}{'' if n == 0 else f':{n}'}", value=SecretStr(value))
            for n, value in enumerate(sorted(values))
        ]
        with self._lock:
            session.canaries.extend(added)
            self._share(session, added)

    # ------------------------------------------------------------------------------- homes
    def _base(self) -> Path:
        base = (self.base_dir or _default_base_dir()).resolve()
        base.mkdir(parents=True, exist_ok=True, mode=0o700)
        return base

    def _namespace_dir(self, base: Path, *, create: bool) -> Path | None:
        """``<base>/<namespace>`` (0700, a real directory owned by this user), or None."""
        if self.namespace is None:
            return None
        path = base / self.namespace
        if create:
            with contextlib.suppress(FileExistsError):
                path.mkdir(mode=0o700)
        try:
            st = os.lstat(path)
        except OSError:
            return None
        if not stat.S_ISDIR(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()):
            raise InvalidRequest(
                f"{path} is not a directory of this user; remove it or set XDG_RUNTIME_DIR to a private tmpfs"
            )
        return path

    def _home(self, session: _Session, trial: Trial, trial_dir: Path) -> Path:
        if session.home is None:
            base = self._base()
            with self._lock:  # a namespace dir is created and removed under the lock
                parent = self._namespace_dir(base, create=True) or base
                prefix = f"{trial.id}-" if self.namespace else f"{_HOME_PREFIX}{trial.id}-"
                home = Path(tempfile.mkdtemp(prefix=prefix, dir=parent))
            home.chmod(stat.S_IRWXU)
            spool = trial_dir.resolve()
            if home == spool or home.is_relative_to(spool):
                _remove_tree(home)
                raise InvalidRequest("the credential directory must be outside the trial spool")
            session.home = home
            try:  # recorded before any value is written, so a crash leaves a trace to clean up
                trial_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
                (trial_dir / CRED_HOME_RECORD).write_text(str(home) + "\n", encoding="utf-8")
                session.record = trial_dir / CRED_HOME_RECORD
            except OSError:
                _remove_tree(home)
                raise
        return session.home

    def _drop_home(self, session: _Session) -> None:
        if session.home is None:
            return
        _remove_tree(session.home)
        if session.record is not None:
            with contextlib.suppress(OSError):
                session.record.unlink()
        if self.namespace is not None:
            with self._lock, contextlib.suppress(OSError):
                session.home.parent.rmdir()  # only when no other trial's home is in it

    def _owned_home(self, path: Path) -> bool:
        """A credential home this broker may wipe: a real directory of this user, named like one."""
        if not path.is_absolute():
            return False
        named = path.name.startswith(_HOME_PREFIX) or (
            self.namespace is not None and path.parent.name == self.namespace
        )
        try:
            st = os.lstat(path)
        except OSError:
            return False
        owner_ok = not hasattr(os, "getuid") or st.st_uid == os.getuid()
        return named and stat.S_ISDIR(st.st_mode) and owner_ok

    def sweep_stale(self, records: Iterable[Path] = ()) -> list[Path]:
        """Wipe credential homes left by a worker that crashed mid-trial: the homes named by
        ``records`` (``cred_home`` files of leftover trial dirs) and everything in this broker's own
        namespace directory. Call it only while no trial runs (the worker holds its work-dir lock).
        Other workers' namespaces and other users' files are never touched. Returns what was wiped."""
        removed: list[Path] = []
        for record in records:
            try:
                home = Path(record.read_text(encoding="utf-8").strip())
            except (OSError, UnicodeDecodeError):
                continue
            if self._owned_home(home):
                _remove_tree(home)
                removed.append(home)
        if self.namespace is not None:
            try:
                ns = self._namespace_dir(self._base(), create=False)
            except InvalidRequest:
                ns = None
            if ns is not None:
                for entry in sorted(ns.iterdir()):
                    if self._owned_home(entry):
                        _remove_tree(entry)
                        removed.append(entry)
                with contextlib.suppress(OSError):
                    ns.rmdir()
        if removed:
            log.warning("wiped %d credential home(s) left by an earlier worker run", len(removed))
        return removed

    def _write_file(self, home: Path, rel: str, data: bytes, *, writable: bool) -> Path:
        target = (home / rel).resolve()
        if not target.is_relative_to(home):
            raise InvalidRequest(f"credential file {rel!r} escapes the credential home")
        target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        target.chmod(stat.S_IRUSR | stat.S_IWUSR if writable else stat.S_IRUSR)
        return target

    def _materialize_one(
        self, session: _Session, trial: Trial, cl: CredentialLease, trial_dir: Path
    ) -> MaterializedCredential:
        mc = MaterializedCredential(account=cl.account, provider=cl.provider.value, base_url=cl.base_url)
        ref = cl.credential
        if ref is None:
            return mc  # an endpoint without auth (e.g. a local OpenAI-compatible server)
        data, source = self._resolve(cl.account, ref)
        if cl.identity:
            claims = identity_claims(data.decode("utf-8", errors="replace"))
            if claims and cl.identity.strip().lower() not in claims:
                raise PolicyDenied(
                    "core.account.identity",
                    "log in again as the account's registered identity, or update the account's identity",
                    f"the credential for account {cl.account!r} belongs to a different identity",
                )
        self._add_canaries(session, cl.account, ref.source.value, data)
        if ref.inject_env:
            if ref.inject_env in session.env:
                raise InvalidRequest(f"two credentials of this trial inject {ref.inject_env}")
            try:
                text = data.decode("utf-8").strip()
            except UnicodeDecodeError as exc:
                raise CredentialUnavailable(
                    f"account {cl.account!r}: credential is not text, it cannot go in {ref.inject_env}"
                ) from exc
            session.env[ref.inject_env] = SecretStr(text)
            mc.env.append(ref.inject_env)
        if ref.inject_file:
            home = self._home(session, trial, trial_dir)
            writable = ref.writeback and source is not None
            path = self._write_file(home, ref.inject_file, data, writable=writable)
            session.files.append(path)
            session.seen.add(digest_bytes(data))
            session.watched.append((cl.account, path))
            mc.files.append(str(path))
            mc.home = str(home)
            if writable and source is not None:
                session.writebacks.append((cl.account, _Writeback(source, path, digest_bytes(data))))
            elif ref.writeback:
                log.info(
                    "account %s: writeback needs a file source; refreshed values are dropped", cl.account
                )
        return mc

    # ------------------------------------------------------------------------- materialize
    @contextlib.contextmanager
    def materialize(
        self, trial: Trial, leases: Sequence[CredentialLease], trial_dir: Path
    ) -> Iterator[list[MaterializedCredential]]:
        """Expose ``leases`` to one trial for the duration of the context (see the module doc).

        Raises ``PolicyDenied`` (``core.account.owner`` / ``core.account.identity``), ``LeaseLost``
        (expired lease), ``Conflict`` (slot busy or over the local concurrency cap),
        :class:`CredentialUnavailable` (the credential is not on this host) or ``InvalidRequest``.
        """
        self._check(trial, leases)
        self._reserve(leases)
        session = _Session(
            trial=trial.id,
            resources=[cl.lease.resource for cl in leases],
            accounts=[cl.account for cl in leases],
        )
        stack = self._stack()
        with self._lock:  # from now on it sees the other contexts' canaries, and they see its own
            for other in self._live:
                for c in other.canaries:
                    session.others.setdefault(_canary_key(c), c)
            self._live.append(session)
        try:
            materialized = [self._materialize_one(session, trial, cl, trial_dir) for cl in leases]
            if session.home is not None:
                for d in [session.home, *(p for p in session.home.rglob("*") if p.is_dir())]:
                    d.chmod(stat.S_IRUSR | stat.S_IXUSR | (stat.S_IWUSR if session.writebacks else 0))
            stack.append(session)
            try:
                yield materialized
            finally:
                stack.remove(session)
        finally:
            try:
                self.last_writeback = [self._write_back(account, wb) for account, wb in session.writebacks]
            finally:
                self._drop_home(session)
                session.env.clear()
                with self._lock:
                    self._live.remove(session)
                    session.canaries.clear()
                    session.others.clear()
                self._unreserve(leases)

    # ---------------------------------------------------------------------------- writeback
    def _write_back(self, account: str, wb: _Writeback) -> WritebackResult:
        def result(status: str) -> WritebackResult:
            return WritebackResult(account=account, path=str(wb.source), status=status)

        try:
            refreshed = wb.materialized.read_bytes()
        except OSError as exc:
            return result(f"failed:{type(exc).__name__}")
        if digest_bytes(refreshed) == wb.original_digest:
            return result("unchanged")
        if not refreshed.strip():
            return result("skipped:empty")
        try:
            current = wb.source.read_bytes()
        except OSError as exc:
            return result(f"failed:{type(exc).__name__}")
        if digest_bytes(current) != wb.original_digest:
            log.warning("account %s: source credential changed during the trial; not overwriting it", account)
            return result("skipped:source-changed")
        try:
            mode = stat.S_IMODE(wb.source.stat().st_mode)
            fd, tmp = tempfile.mkstemp(prefix=".nacra-wb-", dir=wb.source.parent)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(refreshed)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.chmod(tmp, mode)
                # compare-and-swap: re-check right before the atomic replace
                if digest_bytes(wb.source.read_bytes()) != wb.original_digest:
                    os.unlink(tmp)
                    return result("skipped:source-changed")
                os.replace(tmp, wb.source)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
        except OSError as exc:
            return result(f"failed:{type(exc).__name__}")
        log.info("account %s: refreshed credential written back", account)
        return result("written")
