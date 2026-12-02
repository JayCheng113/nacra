"""Container runtime shim: the containers a harness starts carry the trial's labels.

The worker removes a trial's containers by the exact label ``nacra.trial=<trial id>``
(:class:`nacra.adapters.process.ContainerReaper`), after every attempt and, after a crash, when a
worker starts on that work dir again. A harness that starts containers itself, such as Harbor, does
not put that label on them. So the Harbor adapter puts a small wrapper named like each container
runtime the reaper uses (``docker``, ``podman``) first on the harness's ``PATH``; the wrapper runs
this file with ``python -I -S`` (standard library only)::

    _runtime_shim.py <runtime executable> <state dir> <label>... -- <runtime argv...>

and this file executes the real runtime with the labels added where the runtime's own command line
takes them:

- ``run`` / ``create`` / ``container run`` / ``container create``: ``--label <key>=<value>`` right
  after the command;
- ``compose ... run``: the same, after ``run`` (``docker compose run`` takes ``--label``), and with
  compose files given with ``-f`` also the override file below, so the services ``run`` starts as
  dependencies carry the labels too;
- ``compose ... up`` / ``create`` / ``scale`` / ``watch`` with compose files given with ``-f``: one more
  compose file, written to the state dir, that adds the labels to every service the files define
  (listed with ``compose ... config --services`` first), after the harness's own ``-f`` files.

The runtime's own global options before the command are kept in place and skipped to find it:
Docker's (``--context``/``-c``, ``-H``/``--host``, ``-D``/``--debug``, ``-l``/``--log-level``,
``--config``, ``--tls``, ``--tlsverify``, ``--tlscacert``, ``--tlscert``, ``--tlskey``) and
Podman's (``--connection``/``-c``, ``--url``, ``--identity``, ``--root``, ``--runroot``,
``--runtime``, ``--runtime-flag``, ``--storage-driver``, ``--storage-opt``, ``--cgroup-manager``,
``--log-level``, ``--events-backend``, ``--tmpdir``, ``--network-cmd-path``,
``--network-config-dir``, ``--conmon``, ``--hooks-dir``, ``--module``, ``--ssh``, ``--imagestore``,
``--db-backend``, ``--volumepath``, ``--out``; flags ``--remote``/``-r``, ``--syslog``,
``--noout``, ``--transient-store``), with a value as the next argument, after ``=``
(``--host=unix:///s``, ``--remote=true``) or attached to a short option (``-Hunix:///s``,
``-cname``) (round 11, C16).

Anything else, and anything it does not understand (a global option it does not know before the
command, no ``-f`` file, a service list it cannot read), is executed unchanged: the shim fails open,
so a harness command line works exactly as without it, only without the label. It never removes or
reorders the harness's arguments, and it changes nothing for commands that start no container
(``exec``, ``ps``, ``down``, ``build``...).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Callable, Sequence

_RUNS = frozenset({"run", "create"})
_RUNTIME_VALUE_OPTIONS = frozenset(
    {
        # Docker
        "-c",  # --context (Docker), --connection (Podman)
        "--context",
        "-H",
        "--host",
        "-l",
        "--log-level",
        "--config",
        "--tlscacert",
        "--tlscert",
        "--tlskey",
        # Podman
        "--connection",
        "--url",
        "--identity",
        "--root",
        "--runroot",
        "--runtime",
        "--runtime-flag",
        "--storage-driver",
        "--storage-opt",
        "--cgroup-manager",
        "--events-backend",
        "--tmpdir",
        "--network-cmd-path",
        "--network-config-dir",
        "--conmon",
        "--hooks-dir",
        "--module",
        "--ssh",
        "--imagestore",
        "--db-backend",
        "--volumepath",
        "--out",
    }
)
_RUNTIME_FLAGS = frozenset(
    {"-D", "--debug", "--tls", "--tlsverify", "-r", "--remote", "--syslog", "--noout", "--transient-store"}
)
"""Boolean global options; also taken as ``--flag=true`` (round 11, C16)."""
_RUNTIME_SHORT_VALUES = frozenset(o for o in _RUNTIME_VALUE_OPTIONS if len(o) == 2)
"""Short value options that may have their value attached (``-Hunix:///s``, ``-cname``)."""
_COMPOSE_STARTS = frozenset({"up", "create", "scale", "watch"})  # with -f: the labelling override file
_COMPOSE_VALUE_OPTIONS = frozenset(
    {
        "-f",
        "--file",
        "-p",
        "--project-name",
        "--project-directory",
        "--env-file",
        "--profile",
        "--ansi",
        "--progress",
        "--parallel",
    }
)
_COMPOSE_FLAGS = frozenset({"--compatibility", "--dry-run", "--all-resources"})
_SERVICE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
LIST_TIMEOUT_S = 120.0
"""How long ``compose ... config --services`` may take before the command runs unlabelled."""


def _flags(labels: Sequence[str]) -> list[str]:
    return [part for label in labels for part in ("--label", label)]


def _runtime_globals(args: Sequence[str]) -> int | None:
    """The index of the runtime's command after its own global options (``--context x``, ``-D``,
    ``--host=...``); ``None`` when a global option is not one this shim knows, or nothing follows."""
    i = 0
    while i < len(args):
        arg = args[i]
        if not arg.startswith("-") or arg == "-":
            return i
        name = arg.split("=", 1)[0]
        if name in _RUNTIME_VALUE_OPTIONS:
            if "=" not in arg:
                i += 1  # the value is the next argument
        elif not arg.startswith("--") and arg[:2] in _RUNTIME_SHORT_VALUES:
            pass  # a short option with its value attached: -Hunix:///s, -cname
        elif name not in _RUNTIME_FLAGS:
            return None
        i += 1
    return None


def _compose_globals(args: Sequence[str]) -> tuple[int, bool] | None:
    """For ``compose <globals> <command> ...``: the index of ``<command>`` and whether a compose file
    was given with ``-f``; ``None`` when a global option is not one this shim knows."""
    i, files = 1, False
    while i < len(args):
        arg = args[i]
        if not arg.startswith("-") or arg == "-":
            return i, files
        name = arg.split("=", 1)[0]
        if name in _COMPOSE_VALUE_OPTIONS:
            if "=" not in arg:
                i += 1  # the value is the next argument
            files = files or name in ("-f", "--file")
        elif arg[:2] in ("-f", "-p") and len(arg) > 2:  # a short option with its value attached
            files = files or arg[:2] == "-f"
        elif name not in _COMPOSE_FLAGS:
            return None
        i += 1
    return None


def relabel(
    args: Sequence[str],
    labels: Sequence[str],
    list_services: Callable[[list[str]], list[str] | None],
    write_override: Callable[[list[str]], str],
) -> list[str]:
    """``args`` (the runtime's arguments) with ``labels`` added where the command starts containers;
    ``args`` unchanged otherwise. ``list_services(argv)`` runs the runtime with ``argv`` and returns
    the service names it printed (``None`` on failure); ``write_override(services)`` writes the
    compose file that labels them and returns its path."""
    args = list(args)
    if not args or not labels:
        return args
    start = _runtime_globals(args)
    if start is None:
        return args
    head, args = args[:start], args[start:]  # the runtime's global options stay where they were
    if args[0] in _RUNS:
        return [*head, args[0], *_flags(labels), *args[1:]]
    if args[0] == "container" and len(args) > 1 and args[1] in _RUNS:
        return [*head, *args[:2], *_flags(labels), *args[2:]]
    if args[0] != "compose":
        return [*head, *args]
    found = _compose_globals(args)
    if found is None:
        return [*head, *args]
    at, files = found
    command, options = args[at], args[1:at]
    rest = args[at:]
    if command == "run":
        rest = [command, *_flags(labels), *args[at + 1 :]]  # the one-off container
    elif command not in _COMPOSE_STARTS:
        return [*head, *args]
    if not files:
        # without -f, compose finds its files itself: another -f would replace them
        return [*head, *args[:at], *rest]
    services = list_services([*head, "compose", *options, "config", "--services"])
    if not services:
        return [*head, *args[:at], *rest]
    return [*head, "compose", *options, "-f", write_override(services), *rest]


def _list_services(runtime: str) -> Callable[[list[str]], list[str] | None]:
    def run(argv: list[str]) -> list[str] | None:
        try:
            done = subprocess.run(
                [runtime, *argv],
                capture_output=True,
                text=True,
                timeout=LIST_TIMEOUT_S,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        names = [line.strip() for line in done.stdout.splitlines() if line.strip()]
        if done.returncode != 0 or not names or not all(_SERVICE.match(n) for n in names):
            return None
        return names

    return run


def _write_override(state_dir: str, labels: Sequence[str]) -> Callable[[list[str]], str]:
    def write(services: list[str]) -> str:
        mapping = dict(label.split("=", 1) for label in labels)
        body = {"services": {name: {"labels": mapping} for name in services}}
        os.makedirs(state_dir, mode=0o700, exist_ok=True)
        path = os.path.join(state_dir, f"compose-labels-{os.getpid()}.yaml")
        with open(path, "w", encoding="utf-8") as out:  # JSON is YAML: compose reads it as such
            json.dump(body, out)
        return path

    return write


def main(argv: Sequence[str]) -> int:
    """``<runtime> <state dir> <label>... -- <args...>``: execute the runtime (never returns on
    success)."""
    split = list(argv).index("--")
    runtime, state_dir, *labels = argv[:split]
    args = list(argv[split + 1 :])
    try:
        args = relabel(args, labels, _list_services(runtime), _write_override(state_dir, labels))
    except Exception:  # fail open: run the harness's command as it was
        args = list(argv[split + 1 :])
    os.execv(runtime, [runtime, *args])  # noqa: S606 - the runtime the wrapper names, its argv
    return 127  # pragma: no cover - execv does not return


if __name__ == "__main__":  # pragma: no cover - run by the wrapper as a script
    sys.exit(main(sys.argv[1:]))
