"""The operator guide (``docs/OPERATOR_GUIDE.md``: Sizing and Security notes) and INTERFACES say
what the code does and give the figures of the latest soak: memory, waiting, the arena cap, the
route table and how nacrad is reached."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _text(doc: str) -> str:
    return " ".join((ROOT / doc).read_text(encoding="utf-8").split())


def _bullet(name: str, doc: str = "docs/OPERATOR_GUIDE.md") -> str:
    """The top-level bullet ``- **<name>:**`` (or ``- **<name>.**``) of ``doc``, with its
    sub-bullets, up to the next top-level bullet or heading, whitespace collapsed."""
    lines = (ROOT / doc).read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith((f"- **{name}:**", f"- **{name}.**")))
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith(("- ", "#"))),
        len(lines),
    )
    return " ".join(" ".join(lines[start:end]).split())


def test_memory_notes_give_the_round_7_figures_and_a_rate_budget() -> None:
    """r7-soak-1 / r6-soak-3 / R7 C09: the Memory bullet gives round 7's slopes (9.2 MB a minute by
    default, 3.0 with the arena cap of 2, 4.2 with a fixed mmap threshold), recommends the cap with
    a service manager's memory cap and restart for a home that runs for long, and budgets by rate,
    not 'about 1 GB ... an hour'; the default stays unchanged (an owner decision still open)."""
    from nacra.core.config import ServerConfig

    memory = _bullet("Memory")
    assert "by 5.1 MB a minute" not in memory and "an hour of uptime" not in memory
    assert "Budget about 1 GB" not in memory and "not a recommendation until a longer soak" not in memory
    for figure in ("9.2 MB a minute", "816 MB", "865 MB", "3.0 MB a minute", "4.2 MB a minute"):
        assert figure in memory, figure
    assert "For a home that runs for long, cap glibc's arenas: `server.malloc_arena_max: 2`" in memory
    assert "`Restart=always` with `MemoryMax=`" in memory
    assert "Budget by rate" in memory and "about 10 MB a minute" in memory
    assert ServerConfig().malloc_arena_max is None  # the owner default: no allocator change
    interfaces = _text("docs/INTERFACES.md")
    assert "recommend 2, with a service manager's memory cap and restart" in interfaces


def test_waiting_notes_describe_the_backlog_rule_with_round_7_figures() -> None:
    """r7-soak-2 / r6-soak-5 / R7 C20: the Waiting bullet and INTERFACES say a lingering call answers
    at once only for a backlog (a full page, or events older than linger_s), give round 7's call
    rate before the rule and the measured rate with it; the MCP tool's description says the same."""
    waiting = _bullet("Waiting")
    assert "events already in the log come back at once" not in waiting
    assert "only a backlog comes back at once" in waiting and "2.55-2.67 calls a second" in waiting
    assert "2.0 calls a second" in waiting
    interfaces = _text("docs/INTERFACES.md")
    assert "Only a backlog comes back at once" in interfaces
    assert "already in the log (a follower catching up) returns them at once" not in interfaces
    tools = (ROOT / "src" / "nacra" / "mcp" / "tools.py").read_text(encoding="utf-8")
    assert "events already logged answer at once" not in tools and "backlog older than this" in tools


def test_arena_cap_docs_say_only_a_positive_environment_value_wins() -> None:
    """r7-soak-3 / R7 C21: the docs said the environment variable wins 'when both are set'; only a
    positive MALLOC_ARENA_MAX does (an empty or 0 one caps nothing, and the setting applies)."""
    memory = _bullet("Memory")
    assert "wins when both are set" not in memory
    # R8 C16: "a positive number" read as glibc reads it (a sign, hex and octal; nothing after it)
    assert "The environment variable wins when glibc takes it as a cap" in memory
    assert "`0x2` hex and `010` octal count, nothing may follow the digits" in memory
    interfaces = _text("docs/INTERFACES.md")
    assert "is a number glibc takes as a cap it is not called" in interfaces


def test_memory_diagnostics_notes_give_round_7_pauses_and_the_traced_figure() -> None:
    """r7-soak-4 / R7 C22: the diagnostics sub-bullet gives round 7's report pauses (2-5 s at one
    frame) and says what the traced figure counts; INTERFACES the same."""
    memory = _bullet("Memory")
    assert "each report paused nacrad for 2-5 s" in memory
    assert "report paused nacrad for 12-14 s with almost no commits" not in memory
    assert "`traced since tracing began` figure counts only what was allocated" in memory
    interfaces = _text("docs/INTERFACES.md")
    assert "pauses of 2-5 s at one frame" in interfaces and "pauses of 12-14 s at one frame" not in interfaces


def test_docs_state_no_route_count_that_differs_from_routes() -> None:
    """R7-RT-8 / R7 C30: INTERFACES said 64 routes when ROUTES had 65 (host_forget). The count is
    gone (the table is the list); any count a doc states again must be len(ROUTES)."""
    import re

    from nacra.core.api import ROUTES

    for doc in (
        "README.md",
        "docs/OPERATOR_GUIDE.md",
        "AGENTS.md",
        "docs/INTERFACES.md",
        "docs/design.md",
        "docs/architecture.md",
    ):
        for count in re.findall(r"\b(\d+) (?:HTTP |/v1 )?routes\b", _text(doc)):
            assert int(count) == len(ROUTES), (doc, count, len(ROUTES))
    assert "one route per row of the table" in _text("docs/INTERFACES.md")


def test_docs_say_nacrad_speaks_plain_http_behind_a_tls_proxy() -> None:
    """R7 A5: the README said trials run on any host that reaches the daemon 'over HTTPS', but
    nacrad serves no TLS; the docs say it speaks plain HTTP on loopback and give a minimal TLS
    reverse proxy with server.public_url."""
    for doc in ("README.md", "docs/OPERATOR_GUIDE.md"):
        assert "can reach the daemon over HTTPS," not in _text(doc)
    plain = _bullet("nacrad speaks plain HTTP")
    assert "serves no TLS" in plain and "reverse_proxy 127.0.0.1:7733" in plain
    assert "`server: {public_url: https://cp.example.org}`" in plain and "421" in plain
    assert "serves no TLS" in _text("docs/INTERFACES.md")
    assert "docker compose up -d" not in _text("docs/architecture.md")  # there is no compose file


def test_restart_notes_say_long_leases_get_a_lower_bound_of_a_crash_outage() -> None:
    """R7 C18 (G1 follow-up): restart grace credits leases longer than a trial lease with all of the
    outage after a clean stop and with a lower bound of it after a crash (from one heartbeat after
    the last liveness tick: ``SqliteLeaseManager._credited_outage``); the Memory bullet's restart
    sub-bullet says so, as INTERFACES section 4 does."""
    import inspect

    from nacra.control.leases import SqliteLeaseManager

    memory = _bullet("Memory")
    assert "all of it after a clean stop (SIGTERM, SIGINT)" in memory
    crash = "after a crash a lower bound of it, from one `leases.heartbeat_s` after its last liveness tick"
    assert crash in memory
    assert "tick_s" in inspect.signature(SqliteLeaseManager.grant_restart_grace).parameters
    assert hasattr(SqliteLeaseManager, "_credited_outage")


def test_sizing_notes_give_the_round_8_ranges() -> None:
    """Round 8, C36: the Memory bullet gives a range of default slopes (round 8 measured 5.2 MB a
    minute; the range is 5-10 since round 10, C28) and the combined allocator setting (3.2 MB a
    minute, about 3-4 with the arena cap), and the Reads bullet round 8's global brief figures and
    the in-process time after the indexed lapse check."""
    memory = _bullet("Memory")
    for figure in ("5.2 MB a minute", "about 5-10 MB a minute", "3.2 MB a minute", "about 3-4 MB a minute"):
        assert figure in memory, figure
    assert "neither levels off" in memory
    reads = _bullet("Reads")
    for figure in ("169-175 ms", "494-606 ms", "36-38 ms", "36,701 trials"):
        assert figure in reads, figure


def test_sizing_notes_name_the_smallest_catalog_memory_limit() -> None:
    """Round 8 C14 follow-up: the start-up probe now refuses limits under about 100MB on a fresh
    catalog, so the README's 'lower it on a small control host' gives the floor, as INTERFACES
    section 8 does."""
    readme = _bullet("Memory")
    assert "lower it on a small control host, but to no less than about 128MB" in readme
    assert "anything under about 100MB with DuckDB 2.0" in readme
    assert "about 100MB for a fresh catalog" in _text("docs/INTERFACES.md")


def test_readme_says_unused_mcp_sessions_are_checked_when_another_opens() -> None:
    """R10-SOAK-1 (round 10, C27): the README said a session with no request after its initialize
    ends at 120 s; it is ended only when another session opens, as INTERFACES says."""
    readme = " ".join((ROOT / "docs" / "OPERATOR_GUIDE.md").read_text(encoding="utf-8").split())
    assert "`limits.mcp_session_unused_s` (120 s) old; both are checked when another session opens" in readme
    assert "checked when another session opens" in _text("docs/INTERFACES.md")


def test_memory_notes_give_the_round_10_default_range() -> None:
    """R10-SOAK-2 (round 10, C28): round 10 measured 9.7 MB a minute and a high-water mark of 911 MB
    by default, above the README's 5-9 MB a minute and 816-865 MB."""
    memory = _bullet("Memory")
    assert "expect about 5-9 MB a minute" not in memory
    for figure in ("9.7 MB a minute", "911 MB", "about 5-10 MB a minute", "about 0.9 GB"):
        assert figure in memory, figure
