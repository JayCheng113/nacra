"""Fakes for the CLI tests: a recording ``ControlAPI`` and a runtime that never starts processes."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from nacra.cli.main import app
from nacra.cli.state import CliState
from nacra.core.api import EventPage, Health, Mutation, TokenIssued
from nacra.core.config import NacraConfig
from nacra.core.ids import digest_bytes, new_id
from nacra.core.models import (
    ApprovalClass,
    Lease,
    LeaseKind,
    Plan,
    PlannedTrial,
    Principal,
    Role,
    TokenInfo,
)

NOW = datetime(2026, 1, 1, tzinfo=UTC)
ALICE = Principal(user="alice", role=Role.OWNER)
FAKE_TOKEN = "sk-test-FAKE-cli-token-0001"


def mutation(result: Any, op_id: str = "x:y", *, replayed: bool = False, warnings: list[str] | None = None):
    return Mutation[Any](op_id=op_id, replayed=replayed, seq=7, warnings=warnings or [], result=result)


def make_plan(
    campaign: str = "example", *, create: int = 2, approval: ApprovalClass = ApprovalClass.CONTROLLER
):
    trials = [
        PlannedTrial(
            arm="model-a",
            task="hello",
            task_version="a" * 40,
            kind="agent",
            index=i,
            key=digest_bytes(b"%d" % i),
        )
        for i in range(create)
    ]
    return Plan(
        id="pl_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        campaign=campaign,
        spec_hash=digest_bytes(b"spec"),
        create=trials,
        approval=approval,
        created_at=NOW,
        expires_at=NOW + timedelta(seconds=600),
        created_by=ALICE,
    )


def make_lease(resource: str = "campaign:example") -> Lease:
    return Lease(
        id="ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C",
        kind=LeaseKind.CONTROLLER,
        resource=resource,
        holder=ALICE,
        epoch=1,
        ttl_s=300,
        acquired_at=NOW,
        renewed_at=NOW,
        expires_at=NOW + timedelta(seconds=300),
    )


def make_issued(token: str | None = FAKE_TOKEN, user: str = "alice") -> TokenIssued:
    info = TokenInfo(
        id=new_id("tok"), user=user, role=Role.OWNER, secret_hash=digest_bytes(b"h"), created_at=NOW
    )
    return TokenIssued(info=info, token=token)


class RecordingAPI:
    """Records every call; returns ``responses[name]`` (a value, or a callable of the kwargs)."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.responses: dict[str, Any] = {
            "whoami": ALICE,
            "health": Health(version="0", seq=11, now=NOW),
            "events_wait": EventPage(next_seq=11, timed_out=True),  # an empty log after seq 11
        }

    def __getattr__(self, name: str) -> Callable[..., Any]:
        if name.startswith("_"):
            raise AttributeError(name)

        def method(*args: Any, **kwargs: Any) -> Any:
            if args:
                kwargs = {**{f"arg{i}": a for i, a in enumerate(args)}, **kwargs}
            self.calls.append((name, kwargs))
            if name not in self.responses:
                raise AssertionError(f"unexpected call {name}({kwargs})")
            response = self.responses[name]
            if isinstance(response, BaseException):
                raise response
            return response(**kwargs) if callable(response) else response

        return method

    def names(self) -> list[str]:
        return [name for name, _ in self.calls]

    def last(self, name: str) -> dict[str, Any]:
        return [kwargs for n, kwargs in self.calls if n == name][-1]


@dataclass
class FakeRuntime:
    api: RecordingAPI
    served: list[NacraConfig] = field(default_factory=list)
    workers: list[NacraConfig] = field(default_factory=list)
    controls: list[dict[str, Any]] = field(default_factory=list)
    bootstraps: list[dict[str, Any]] = field(default_factory=list)
    recoveries: list[str] = field(default_factory=list)
    revoked: list[str] = field(default_factory=list)
    issued: TokenIssued = field(default_factory=make_issued)
    exit_code: int = 0

    def control(self, cfg: NacraConfig, *, session: str | None = None, harness: str | None = None) -> Any:
        self.controls.append(
            {"url": cfg.url, "session": session, "harness": harness, "token_file": cfg.client.token_file}
        )
        return self.api

    def worker_api(self, cfg: NacraConfig) -> Any:
        return self.api

    def serve(self, cfg: NacraConfig) -> int:
        self.served.append(cfg)
        return self.exit_code

    def run_worker(self, cfg: NacraConfig, api: Any) -> int:
        self.workers.append(cfg)
        return self.exit_code

    def bootstrap(self, cfg: NacraConfig, *, user: str, display_name: str) -> TokenIssued:
        self.bootstraps.append({"home": cfg.home, "user": user, "display_name": display_name})
        cfg.db_path.write_bytes(b"")  # what a real bootstrap leaves behind
        return self.issued

    def recover_owner(self, cfg: NacraConfig, *, user: str) -> TokenIssued:
        self.recoveries.append(user)
        return self.issued

    def revoke_token(self, cfg: NacraConfig, *, token: TokenInfo) -> None:
        self.revoked.append(token.id)


@dataclass
class Cli:
    api: RecordingAPI
    runtime: FakeRuntime
    home: Path

    def __call__(self, *args: str, input: str | None = None) -> Result:
        return CliRunner().invoke(app, list(args), obj=CliState(runtime=self.runtime), input=input)


@pytest.fixture
def cli(nacra_home: Path, monkeypatch: pytest.MonkeyPatch) -> Cli:
    # serve/up check the address first; the default port may be in use on this machine
    monkeypatch.setattr("nacra.control.ports.address_in_use", lambda host, port: False)
    api = RecordingAPI()
    return Cli(api=api, runtime=FakeRuntime(api=api), home=nacra_home)


class Factories:
    now = NOW
    alice = ALICE
    token = FAKE_TOKEN
    mutation = staticmethod(mutation)
    plan = staticmethod(make_plan)
    lease = staticmethod(make_lease)
    issued = staticmethod(make_issued)


@pytest.fixture
def fx() -> Factories:
    return Factories()
