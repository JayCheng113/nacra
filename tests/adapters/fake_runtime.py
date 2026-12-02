"""A stand-in for a container runtime CLI (``docker``/``podman``), used only by the adapter tests.

It keeps its "containers" in ``$FAKE_RUNTIME_STATE`` (JSON: id -> labels) and logs every argv to
``$FAKE_RUNTIME_LOG`` (one JSON line each). It understands what the runtime shim and the container
reaper send: ``run``/``create`` with ``--label k=v`` (prints a new id), ``compose <globals> config
--services`` (the services of ``$FAKE_RUNTIME_SERVICES``), ``compose <globals> up|create`` (one
container per service, labelled from the ``services.<name>.labels`` of the JSON compose files given
with ``-f``), ``compose ... run`` with ``--label``, ``ps -aq --filter label=k=v`` and ``rm -f <ids>``.
Anything else is only logged.
"""

from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path


def _state() -> dict[str, dict[str, str]]:
    path = Path(os.environ["FAKE_RUNTIME_STATE"])
    return json.loads(path.read_text()) if path.exists() else {}


def _save(state: dict[str, dict[str, str]]) -> None:
    Path(os.environ["FAKE_RUNTIME_STATE"]).write_text(json.dumps(state))


def _labels(args: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for i, arg in enumerate(args):
        if arg in ("--label", "-l") and i + 1 < len(args):
            key, _, value = args[i + 1].partition("=")
            out[key] = value
    return out


def _create(labels: dict[str, str]) -> str:
    state = _state()
    cid = uuid.uuid4().hex
    state[cid] = labels
    _save(state)
    return cid


def main(argv: list[str]) -> int:
    with open(os.environ["FAKE_RUNTIME_LOG"], "a") as log:
        log.write(json.dumps(argv) + "\n")
    if argv[:1] in (["run"], ["create"]):
        print(_create(_labels(argv[1:])))
        return 0
    if argv[:1] == ["ps"]:
        wanted = [a.removeprefix("label=") for a in argv if a.startswith("label=")]
        for cid, labels in _state().items():
            have = {f"{k}={v}" for k, v in labels.items()}
            if all(w in have for w in wanted):
                print(cid)
        return 0
    if argv[:2] == ["rm", "-f"]:
        state = _state()
        for cid in argv[2:]:
            state.pop(cid, None)
        _save(state)
        return 0
    if argv[:1] == ["compose"]:
        files = [argv[i + 1] for i, a in enumerate(argv) if a == "-f" and i + 1 < len(argv)]
        services = [s for s in os.environ.get("FAKE_RUNTIME_SERVICES", "main").split(",") if s]
        if argv[-2:] == ["config", "--services"]:
            print("\n".join(services))
            return 0
        if "up" in argv or "create" in argv:
            for name in services:
                labels = {"com.docker.compose.service": name}
                for f in files:
                    try:
                        data = json.loads(Path(f).read_text())
                    except (OSError, ValueError):
                        continue
                    labels.update(((data.get("services") or {}).get(name) or {}).get("labels") or {})
                _create(labels)
            return 0
        if "run" in argv:
            print(_create(_labels(argv[argv.index("run") + 1 :])))
            return 0
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
