"""Round 11 (C11): an account's credential.inject_env under the reserved NACRA_ prefix is refused
by account_put (the trial's own NACRA_* variables would silently override the key), and for an
account stored before, the command adapter does not point NACRA_MODEL_API_KEY_ENV at it."""

from __future__ import annotations

import logging

import pytest
from control_fakes import ALICE, Env

from nacra.adapters.command import MODEL_KEY_ENV, model_endpoint_env
from nacra.core.adapter_rpc import MaterializedCredential
from nacra.core.errors import InvalidRequest
from nacra.core.models import Account, CredentialRef, CredentialSource, ProviderKind


def _account(inject: str) -> Account:
    ref = CredentialRef(source=CredentialSource.ENV, locator="LAB_KEY", inject_env=inject)
    return Account(name="acc", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref)


@pytest.mark.parametrize("name", ["NACRA_OUTPUT_DIR", "NACRA_MODEL_API_KEY_ENV", "NACRA_ANYTHING"])
def test_account_put_refuses_a_reserved_inject_env(env: Env, name: str) -> None:
    with pytest.raises(InvalidRequest) as err:
        env.api(ALICE).account_put(_account(name), env.op())
    assert err.value.details["field"] == "credential.inject_env"
    assert name in err.value.message and "NACRA_" in err.value.details["fix"]
    assert env.plane.repo.account("acc") is None


def test_account_put_accepts_other_inject_env_names(env: Env) -> None:
    for i, name in enumerate(["FAKE_KEY", "OPENAI_API_KEY", "NACRAX_KEY"]):
        account = _account(name)
        env.api(ALICE).account_put(account, env.op(), if_version=i or None)
    stored = env.plane.repo.account("acc")
    assert stored is not None and stored.credential is not None
    assert stored.credential.inject_env == "NACRAX_KEY"


def test_a_stored_reserved_inject_env_is_not_named_as_the_key(caplog: pytest.LogCaptureFixture) -> None:
    reserved = MaterializedCredential(account="old", provider="openrouter", env=["NACRA_OUTPUT_DIR"])
    with caplog.at_level(logging.WARNING, logger="nacra.adapters.command"):
        assert MODEL_KEY_ENV not in model_endpoint_env([reserved])
    assert "account old" in caplog.text and "NACRA_OUTPUT_DIR" in caplog.text
    fine = MaterializedCredential(account="new", provider="openrouter", env=["FAKE_KEY"])
    assert model_endpoint_env([reserved, fine])[MODEL_KEY_ENV] == "FAKE_KEY"
