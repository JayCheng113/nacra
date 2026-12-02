"""Hookup snippets for a Nacra home other than the default one."""

from __future__ import annotations

from pathlib import Path

from nacra.mcp.hookup import agents_dir_for, format_hookup, home_option_for, hookup_json, hookup_snippets


def test_hookup_for_a_custom_home_passes_home_to_token_create(tmp_path: Path) -> None:
    user_home = tmp_path / "user"
    lab = tmp_path / "lab home"  # outside the user's home, with a space
    home = home_option_for(lab, user_home=user_home)
    assert home == str(lab.absolute())
    agents = agents_dir_for(lab, user_home=user_home)
    text = format_hookup("http://127.0.0.1:7751", agents_dir=agents, home=home)
    mints = [line for line in text.splitlines() if "token create" in line]
    assert len(mints) == 5  # one per agent harness
    quoted = "'" + str(lab.absolute()) + "'"
    assert all(line.startswith(f"nacra --home {quoted} token create") for line in mints), mints
    shim = next(s for s in hookup_snippets("http://127.0.0.1:7751", home=home) if "stdio" in s.harness)
    assert f"-- nacra --home {quoted} mcp --harness claude-code" in shim.text
    assert hookup_json("http://127.0.0.1:7751", home=home)["home"] == str(lab.absolute())


def test_hookup_for_the_default_home_passes_no_home(tmp_path: Path) -> None:
    user_home = tmp_path / "user"
    assert home_option_for(user_home / ".nacra", user_home=user_home) is None
    assert home_option_for(user_home / "lab", user_home=user_home) == "~/lab"
    text = format_hookup("http://127.0.0.1:7733")
    assert "--home" not in text
    assert "nacra token create --role controller --agent claude" in text
    under = format_hookup(
        "http://127.0.0.1:7733", home=home_option_for(user_home / "lab", user_home=user_home)
    )
    assert "nacra --home ~/lab token create" in under
