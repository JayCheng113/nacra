"""How to connect agent harnesses to Nacra's MCP server (printed by ``nacra serve``/``up``/``hookup``).

Every agent gets its **own sub-token**, minted by its human into a 0600 file
(``nacra token create --role controller --agent <name> --harness <harness> --token-file ...``), and
connects with that. Never hand an agent your own (owner) token, and never export it in a shell agents
start from: a call made with a human token and no session header counts as the human, so any process
holding it could ratify verdicts, approve plans or mint tokens. A sub-token always acts as an agent
session, which the control plane refuses for those human-only operations.

The snippets never contain a token value: they read the agent's token file, or name the environment
variable (``NACRA_AGENT_TOKEN``) that only that agent's process gets. Token files live in
``<home>/agents/`` of the Nacra home in use (``agents_dir``; ``~/.nacra/agents`` by default). For a
home other than the default (``--home`` or ``NACRA_HOME``), every ``nacra`` line of the snippets
passes ``--home <home>`` (:func:`home_option_for`), so a line pasted into another shell uses the same
home, its client token and its URL.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

__all__ = [
    "AGENT_TOKEN_ENV",
    "DEFAULT_AGENTS_DIR",
    "MCP_PATH",
    "TOKEN_ENV",
    "Hookup",
    "agent_token_file",
    "agents_dir_for",
    "format_hookup",
    "home_option_for",
    "hookup_json",
    "hookup_snippets",
    "mcp_url",
    "mint_command",
]

DEFAULT_AGENTS_DIR = "~/.nacra/agents"

MCP_PATH = "/mcp"
"""Path of the MCP endpoint on nacrad."""

TOKEN_ENV = "NACRA_TOKEN"  # noqa: S105 (the name of an environment variable, not a token)
"""What the ``nacra`` CLI and the ``nacra mcp`` shim read the token from."""

AGENT_TOKEN_ENV = "NACRA_AGENT_TOKEN"  # noqa: S105 (the name of an environment variable, not a token)
"""The variable an agent harness reads its own sub-token from (set only for that agent's process)."""


@dataclass(frozen=True, slots=True)
class Hookup:
    harness: str  # "Claude Code", "Codex", "Gemini CLI"
    where: str  # "shell" or the config file to add the text to
    text: str
    setup: tuple[str, ...] = field(default=())  # shell lines to run first (mint the agent's token)
    notes: tuple[str, ...] = field(default=())  # what the harness needs besides (printed as comments)

    @property
    def heading(self) -> str:
        return (
            f"{self.harness}: run in a shell"
            if self.where == "shell"
            else f"{self.harness}: add to {self.where}"
        )


def mcp_url(base_url: str) -> str:
    """The MCP endpoint for a control-plane base URL (``http://127.0.0.1:7733`` -> ``.../mcp``)."""
    base = base_url.rstrip("/")
    return base if base.endswith(MCP_PATH) else base + MCP_PATH


def agents_dir_for(home: Path, user_home: Path | None = None) -> str:
    """``<home>/agents`` as the snippets print it: with ``~`` when it lies under the user's home."""
    agents = Path(home).expanduser().absolute() / "agents"
    try:
        base = (user_home or Path.home()).absolute()
    except RuntimeError:  # no home directory known
        return str(agents)
    try:
        return "~/" + agents.relative_to(base).as_posix()
    except ValueError:
        return str(agents)


def home_option_for(home: Path, user_home: Path | None = None) -> str | None:
    """The ``--home`` value the snippets pass for ``home``: ``None`` for the default home
    (``~/.nacra``), else the path as :func:`agents_dir_for` prints it (with ``~`` under the user's
    home)."""
    path = Path(home).expanduser().absolute()
    try:
        base = (user_home or Path.home()).absolute()
    except RuntimeError:  # no home directory known
        return str(path)
    if path == base / ".nacra":
        return None
    try:
        return "~/" + path.relative_to(base).as_posix()
    except ValueError:
        return str(path)


def _nacra(home: str | None) -> str:
    """``nacra``, with ``--home <home>`` for a home other than the default."""
    return "nacra" if home is None else f"nacra --home {_quoted(home)}"


def _quoted(path: str) -> str:
    """A path for a shell line: anything unusual is single-quoted, a leading ``~/`` stays outside the
    quotes so the shell still expands it."""
    if all(c.isalnum() or c in "/._-~" for c in path):
        return path
    prefix, rest = ("~/", path[2:]) if path.startswith("~/") else ("", path)
    return prefix + "'" + rest.replace("'", "'\\''") + "'"


def agent_token_file(harness: str, agents_dir: str = DEFAULT_AGENTS_DIR) -> str:
    """Where the snippets keep an agent's sub-token (``<agents_dir>/<harness>.token``)."""
    return _quoted(f"{agents_dir.rstrip('/')}/{harness}.token")


def mint_command(
    agent: str,
    harness: str,
    *,
    role: str = "controller",
    agents_dir: str = DEFAULT_AGENTS_DIR,
    home: str | None = None,
) -> str:
    """The human's command that issues an agent sub-token into its file (0600, shown nowhere)."""
    return (
        f"{_nacra(home)} token create --role {role} --agent {agent} --harness {harness} "
        f"--token-file {agent_token_file(harness, agents_dir)}"
    )


def _launch(harness: str, program: str, agents_dir: str) -> str:
    token = f'{AGENT_TOKEN_ENV}="$(cat {agent_token_file(harness, agents_dir)})"'
    return f"# start it with its own token only: {token} {program}"


def hookup_snippets(
    base_url: str, *, name: str = "nacra", agents_dir: str = DEFAULT_AGENTS_DIR, home: str | None = None
) -> list[Hookup]:
    """Snippets for Claude Code (HTTP and stdio), Codex, Gemini CLI and Antigravity CLI, each with its
    own sub-token. ``home``: the ``--home`` every ``nacra`` line passes (:func:`home_option_for`;
    ``None``: none).

    Antigravity CLI (``agy``) reads ``~/.gemini/config/mcp_config.json`` or
    ``<workspace>/.agents/mcp_config.json`` and speaks only stdio (``command``) and Streamable HTTP
    (``serverUrl``), not Gemini CLI's ``httpUrl``; whether it expands ``${VAR}`` in headers is not
    documented, so its snippet starts the ``nacra mcp`` stdio shim with the agent's token file
    instead of putting a token in a header."""
    url = mcp_url(base_url)
    base = url[: -len(MCP_PATH)]
    claude = agent_token_file("claude-code", agents_dir)
    gemini = {
        "mcpServers": {name: {"httpUrl": url, "headers": {"Authorization": f"Bearer ${AGENT_TOKEN_ENV}"}}}
    }
    agy_args = [*(["--home", home] if home is not None else []), "--url", base, "mcp"]
    agy_args += ["--harness", "antigravity", "--token-file", f"{agents_dir.rstrip('/')}/antigravity.token"]
    antigravity = {"mcpServers": {name: {"command": "nacra", "args": agy_args}}}
    return [
        Hookup(
            "Claude Code",
            "shell",
            f'claude mcp add --transport http {name} {url} --header "Authorization: Bearer $(cat {claude})"',
            setup=(mint_command("claude", "claude-code", agents_dir=agents_dir, home=home),),
        ),
        Hookup(
            "Claude Code (stdio shim)",
            "shell",
            f'claude mcp add --env NACRA_URL={base} --env {TOKEN_ENV}="$(cat {claude})" {name} '
            f"-- {_nacra(home)} mcp --harness claude-code",
            setup=(mint_command("claude", "claude-code", agents_dir=agents_dir, home=home),),
        ),
        Hookup(
            "Codex",
            "~/.codex/config.toml",
            f'[mcp_servers.{name}]\nurl = "{url}"\nbearer_token_env_var = "{AGENT_TOKEN_ENV}"',
            setup=(
                mint_command("codex", "codex", agents_dir=agents_dir, home=home),
                _launch("codex", "codex", agents_dir),
            ),
        ),
        Hookup(
            "Gemini CLI",
            "~/.gemini/settings.json",
            json.dumps(gemini, indent=2),
            setup=(
                mint_command("gemini", "gemini-cli", agents_dir=agents_dir, home=home),
                _launch("gemini-cli", "gemini", agents_dir),
            ),
        ),
        Hookup(
            "Antigravity CLI",
            "~/.gemini/config/mcp_config.json (or <workspace>/.agents/mcp_config.json)",
            json.dumps(antigravity, indent=2),
            setup=(mint_command("antigravity", "antigravity", agents_dir=agents_dir, home=home),),
            notes=(
                "agy speaks stdio (command) and Streamable HTTP (serverUrl) only: the Gemini CLI "
                "httpUrl snippet does not work for it",
                f"headless agy -p needs an allow rule for the tools: mcp({name}/*)",
            ),
        ),
    ]


def hookup_json(
    base_url: str, *, name: str = "nacra", agents_dir: str = DEFAULT_AGENTS_DIR, home: str | None = None
) -> dict:
    """The snippets as data (``nacra --json hookup``)."""
    return {
        "mcp_url": mcp_url(base_url),
        "agents_dir": agents_dir,
        "home": home,
        "snippets": [
            {**asdict(h), "setup": list(h.setup), "notes": list(h.notes)}
            for h in hookup_snippets(base_url, name=name, agents_dir=agents_dir, home=home)
        ],
    }


def format_hookup(
    base_url: str, *, name: str = "nacra", agents_dir: str = DEFAULT_AGENTS_DIR, home: str | None = None
) -> str:
    """Human-readable block of every snippet."""
    lines = [
        f"Connect each agent to {mcp_url(base_url)} with its own sub-token, never your owner token.",
        "Agent sessions can drive campaigns but never ratify, approve, pause or mint tokens; a process",
        "holding your owner token can. An agent sees the tools its sub-token's role may call: the",
        "controller tokens below drive campaigns; mint --role builder for an agent that edits tasks",
        "(it sees the workspace tools instead of the campaign ones). An agent's session is its",
        "sub-token: give two agents two sub-tokens (another --agent and --token-file).",
        "",
    ]
    for snippet in hookup_snippets(base_url, name=name, agents_dir=agents_dir, home=home):
        lines.append(f"# {snippet.heading}")
        lines.extend(f"# {note}" for note in snippet.notes)
        lines.extend(snippet.setup)
        lines.extend(snippet.text.splitlines())
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
