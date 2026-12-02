from __future__ import annotations

from pathlib import Path

import pytest

from nacra.core.config import DEFAULT_PORT, ensure_home, load_config, nacra_home
from nacra.core.errors import InvalidRequest


def test_default_home_is_dot_nacra() -> None:
    assert nacra_home({}) == Path("~/.nacra").expanduser().absolute()
    assert nacra_home({"NACRA_HOME": "/srv/y"}) == Path("/srv/y")


def test_defaults_and_layout(nacra_home: Path) -> None:
    cfg = load_config(env={"NACRA_HOME": str(nacra_home)})
    assert cfg.home == nacra_home
    assert cfg.db_path == nacra_home / "nacra.db"
    assert cfg.worker.work_dir == nacra_home / "work"
    assert cfg.url == f"http://127.0.0.1:{DEFAULT_PORT}"
    tiers = cfg.store_tiers()
    assert tiers[0].scheme == "fs" and tiers[0].options["root"] == str(nacra_home / "store")
    ensure_home(cfg)
    assert (nacra_home / "policies").is_dir() and (nacra_home / "ws").is_dir()


def test_file_and_env_overrides(nacra_home: Path) -> None:
    nacra_home.mkdir(parents=True)
    (nacra_home / "config.yaml").write_text(
        "server:\n  port: 9100\nworker:\n  work_dir: spool\n  slots: 4\n"
    )
    cfg = load_config(nacra_home, env={"NACRA_URL": "https://cp.example.org/"})
    assert cfg.server.port == 9100
    assert cfg.worker.work_dir == nacra_home / "spool" and cfg.worker.slots == 4
    assert cfg.url == "https://cp.example.org"


def test_token_only_from_env_or_token_file(nacra_home: Path) -> None:
    cfg = load_config(nacra_home, env={})
    assert cfg.client.read_token(env={}) is None
    token = cfg.client.read_token(env={"NACRA_TOKEN": "ytk-test-FAKE"})
    assert token is not None and token.get_secret_value() == "ytk-test-FAKE"
    assert "ytk-test-FAKE" not in repr(token)


def test_an_empty_nacra_token_is_an_error(nacra_home: Path) -> None:
    """R5 C30: a NACRA_TOKEN that is set but empty or blank (a failed $(cat ...)) is refused, never a
    fallback to client.token_file, which usually holds the owner's token."""
    from nacra.core.config import EmptyTokenVariable

    nacra_home.mkdir(parents=True)
    (nacra_home / "owner.token").write_text("sk-test-FAKE-owner\n")
    (nacra_home / "config.yaml").write_text("client: {token_file: owner.token}\n")
    cfg = load_config(nacra_home, env={})
    assert cfg.client.read_token(env={}).get_secret_value() == "sk-test-FAKE-owner"  # unset: the file
    for blank in ("", "  ", "\n"):
        with pytest.raises(EmptyTokenVariable) as caught:
            cfg.client.read_token(env={"NACRA_TOKEN": blank})
        assert caught.value.code == "usage" and caught.value.details["field"] == "NACRA_TOKEN"
        assert "set but empty" in caught.value.message and "unset it" in caught.value.details["fix"]
    # a worker that prefers its file reads it before the variable
    assert cfg.client.read_token(env={"NACRA_TOKEN": ""}, prefer_file=True) is not None


def test_token_whitespace_is_stripped_and_an_empty_token_file_is_a_usage_error(nacra_home: Path) -> None:
    """R6 C19: surrounding whitespace of NACRA_TOKEN is stripped, as the file's always was;
    whitespace or a control character inside the token, and an empty, blank or several-word token
    file, are usage errors naming the variable or the file (never the value), not a request that
    fails as 'unavailable'."""
    from nacra.core.config import TokenSourceError

    cfg = load_config(nacra_home, env={})
    for padded in ("sk-test-FAKE-tok ", "sk-test-FAKE-tok\n", " sk-test-FAKE-tok\r\n"):
        assert cfg.client.read_token(env={"NACRA_TOKEN": padded}).get_secret_value() == "sk-test-FAKE-tok"
    for inner in ("sk-test-FAKE\ntok", "sk-test FAKE", "sk-test-\x1bFAKE", "sk-test-FAKE-t\u00f6k"):
        with pytest.raises(TokenSourceError) as caught:
            cfg.client.read_token(env={"NACRA_TOKEN": inner})
        err = caught.value
        assert (
            err.code == "usage"
            and err.details["field"] == "NACRA_TOKEN"
            and "inside the token" in err.message
        )
        assert "FAKE" not in err.message and "FAKE" not in str(err.details)
    nacra_home.mkdir(parents=True, exist_ok=True)
    path = nacra_home / "w.token"
    on_file = cfg.client.model_copy(update={"token_file": path})
    for content, says in (
        ("", "is empty"),
        ("  \n", "is empty"),
        ("sk-test-FAKE\nsecond\n", "inside the token"),
    ):
        path.write_text(content)
        with pytest.raises(TokenSourceError) as caught:
            on_file.read_token(env={})
        assert (
            caught.value.code == "usage"
            and says in caught.value.message
            and str(path) in caught.value.message
        )
        assert "FAKE" not in caught.value.message
    path.write_bytes(b"\xff\xfe")
    with pytest.raises(TokenSourceError, match="not UTF-8 text"):
        on_file.read_token(env={})
    path.write_text("sk-test-FAKE-file\n")
    assert on_file.read_token(env={}).get_secret_value() == "sk-test-FAKE-file"


def test_bad_config_is_invalid_request(nacra_home: Path) -> None:
    nacra_home.mkdir(parents=True)
    (nacra_home / "config.yaml").write_text("server: [1, 2]\n")
    with pytest.raises(InvalidRequest):
        load_config(nacra_home, env={})
    (nacra_home / "config.yaml").write_text("unknown_key: 1\n")
    with pytest.raises(InvalidRequest):
        load_config(nacra_home, env={})


def test_a_frame_size_above_the_bound_fails_at_load(nacra_home: Path) -> None:
    """G4 follow-up of C36: store.frame_size above MAX_FRAME_SIZE is refused when the config loads,
    not first when a worker builds a bundle; the two bounds are the same number."""
    from nacra.core.config import StoreConfig
    from nacra.store.seekable import MAX_FRAME_SIZE

    nacra_home.mkdir(parents=True)
    (nacra_home / "config.yaml").write_text(f"store:\n  frame_size: {MAX_FRAME_SIZE + 1}\n")
    with pytest.raises(InvalidRequest):
        load_config(nacra_home, env={})
    (nacra_home / "config.yaml").write_text(f"store:\n  frame_size: {MAX_FRAME_SIZE}\n")
    assert load_config(nacra_home, env={}).store.frame_size == MAX_FRAME_SIZE
    assert any(
        getattr(m, "le", None) == MAX_FRAME_SIZE for m in StoreConfig.model_fields["frame_size"].metadata
    )


def test_the_catalog_memory_limit_is_configurable(nacra_home: Path) -> None:
    """C11 (owner decision pending, safe default): limits.query_memory_limit sets the DuckDB
    memory_limit of the catalog's query database; 1GB by default; a value DuckDB cannot read is
    refused when the config loads."""
    from nacra.store.factories import open_catalog

    assert load_config(nacra_home, env={}).limits.query_memory_limit == "1GB"
    nacra_home.mkdir(parents=True)
    (nacra_home / "config.yaml").write_text("limits:\n  query_memory_limit: 256MiB\n")
    cfg = load_config(nacra_home, env={})
    catalog = open_catalog(cfg)
    assert catalog.memory_limit == "256MiB"
    assert catalog.query("SELECT current_setting('memory_limit') AS m").rows == [["256.0 MiB"]]
    for bad in ("0GB", "10", "1PB", "120%", "lots"):
        (nacra_home / "config.yaml").write_text(f"limits:\n  query_memory_limit: '{bad}'\n")
        with pytest.raises(InvalidRequest):
            load_config(nacra_home, env={})


def test_query_memory_limit_refuses_non_ascii_digits(nacra_home: Path) -> None:
    """R6-ST-4: a fullwidth digit ('\\uff11GB') passed the config check (\\d and float() take any
    Unicode digit) and nacrad then exited calling it 'too small'. Only ASCII digits, spaces and
    unit letters are a size (not the Kelvin sign for K); a value DuckDB still does not read is
    refused at open as not a memory limit, not as too small."""
    from nacra.store.catalog import ParquetCatalog

    nacra_home.mkdir(parents=True)
    fullwidth_one, arabic_one, kelvin = chr(0xFF11), chr(0x661), chr(0x212A)  # escapes, not literals
    em_space, ideographic_space, fullwidth_stop = chr(0x2003), chr(0x3000), chr(0xFF0E)
    for bad in (
        fullwidth_one + "GB",
        arabic_one + "GB",
        "1" + kelvin + "B",
        "1GB" + ideographic_space,
        em_space + "1GB",
        "1" + fullwidth_stop + "5GB",
    ):
        (nacra_home / "config.yaml").write_text(
            f"limits:\n  query_memory_limit: '{bad}'\n", encoding="utf-8"
        )
        with pytest.raises(InvalidRequest) as refused:
            load_config(nacra_home, env={})
        assert "expected a size with a unit" in str(refused.value), bad
    with pytest.raises(InvalidRequest) as refused:
        ParquetCatalog(nacra_home / "catalog", memory_limit=fullwidth_one + "GB")  # past the config check
    assert "is not a memory limit" in refused.value.message and "too small" not in refused.value.message
    assert refused.value.details["field"] == "limits.query_memory_limit"


def test_an_empty_adapter_argv_element_is_named(nacra_home: Path) -> None:
    """R10-T10 (round 10, C35): an argv list ending in "" was reported as 'needs a non-empty argv
    list'; the empty element is named, and the error is one line per problem."""
    from nacra.core.config import InvalidConfig

    nacra_home.mkdir(parents=True)
    (nacra_home / "config.yaml").write_text(
        'worker:\n  adapters:\n    x: [/usr/bin/python3, -s, a.py, mode, ""]\n'
    )
    with pytest.raises(InvalidConfig) as refused:
        load_config(nacra_home, env={})
    lines = refused.value.message.splitlines()
    assert lines[0].startswith("invalid configuration (") and lines[1:] == [
        "worker.adapters: adapter 'x': argv[4] is empty"
    ]
    (nacra_home / "config.yaml").write_text("worker:\n  adapters:\n    x: []\n")
    with pytest.raises(InvalidConfig, match="needs a non-empty argv list"):
        load_config(nacra_home, env={})
