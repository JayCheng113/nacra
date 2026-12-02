"""Round 6 (C37): the CLI's fix for a command run without a token names the config line to paste
(never the HTTP 'send Authorization: Bearer' wording), and `init`/`up --token-file` print it."""

from __future__ import annotations

from pathlib import Path

import pytest

from nacra.cli.runtime import DefaultRuntime
from nacra.core.config import load_config
from nacra.core.errors import Unauthorized


def _refusal(home: Path) -> Unauthorized:
    cfg = load_config(home, env={})
    with pytest.raises(Unauthorized) as caught:
        DefaultRuntime().control(cfg)
    return caught.value


def test_no_token_fix_names_the_config_line_when_owner_token_exists(nacra_home: Path) -> None:
    nacra_home.mkdir(parents=True)
    fix = _refusal(nacra_home).details["fix"]
    assert "set NACRA_TOKEN" in fix and "client: {token_file: <file>}" in fix
    assert "Authorization" not in fix and "token create" not in fix
    (nacra_home / "owner.token").write_text("sk-test-FAKE-owner\n")
    fix = _refusal(nacra_home).details["fix"]
    assert fix == (
        f"add `client: {{token_file: owner.token}}` to {nacra_home / 'config.yaml'}, or set NACRA_TOKEN "
        "to the token"
    )
    (nacra_home / "config.yaml").write_text("client: {token_file: gone.token}\n")
    fix = _refusal(nacra_home).details["fix"]
    assert f"names {nacra_home / 'gone.token'}, which does not exist" in fix


def test_init_prints_the_config_line_for_its_token_file(cli, nacra_home: Path) -> None:
    token_file = nacra_home / "owner.token"
    result = cli("init", "--token-file", str(token_file))
    assert result.exit_code == 0, result.output
    assert f"for your own CLI, add this line to {nacra_home / 'config.yaml'}" in result.stdout
    assert "  client: {token_file: owner.token}" in result.stdout.splitlines()
    elsewhere = nacra_home.parent / "keys" / "mine.token"
    result = cli("init", "--recover-owner", "alice", "--token-file", str(elsewhere))
    assert result.exit_code == 0, result.output
    assert f"  client: {{token_file: {elsewhere}}}" in result.stdout.splitlines()


def test_no_token_fix_on_a_home_with_users_names_recover_owner(nacra_home: Path) -> None:
    """Round 7 (C32b): on an initialized home (its database exists) `nacra init` refuses ('the
    control plane already has users'), so neither the message nor the fix suggests it: the fix
    names `init --recover-owner` for an owner who lost their token."""
    nacra_home.mkdir(parents=True)
    (nacra_home / "nacra.db").write_bytes(b"")  # what `nacra init` leaves behind
    refusal = _refusal(nacra_home)
    assert "`nacra init` issues the first token" not in refusal.message
    fix = refusal.details["fix"]
    assert "set NACRA_TOKEN" in fix and "client: {token_file: <file>}" in fix
    assert "nacra init --recover-owner <owner> --token-file <new file>" in fix
    assert "writes the first one" not in fix


# ================================================================ R8 C30: the nacrad of another home


def test_the_runtime_gives_the_client_this_home_s_id(nacra_home: Path, monkeypatch) -> None:
    """R8 C30: the CLI's client knows its home's id (from the home's database on this host), so a
    401 from the nacrad of another home can say so; without a database it gets none."""
    from nacra.control.db import Database, read_home_id

    monkeypatch.setattr("nacra.cli.runtime.wait_for_local_server", lambda cfg: None)
    monkeypatch.setenv("NACRA_TOKEN", "sk-test-FAKE-runtime")
    cfg = load_config(nacra_home)
    with DefaultRuntime().control(cfg) as before:  # type: ignore[attr-defined]
        assert before._home_id is None
    nacra_home.mkdir(parents=True, exist_ok=True)
    db = Database(cfg.db_path, read_connections=0)
    home_id = db.home_id
    db.close()
    assert home_id.startswith("home_") and read_home_id(cfg.db_path) == home_id
    with DefaultRuntime().control(cfg) as client:  # type: ignore[attr-defined]
        assert client._home_id == home_id
    again = Database(cfg.db_path, read_connections=0)  # the id is made once and kept
    assert again.home_id == home_id
    again.close()
