"""A stand-in for ``uv`` used by the harbor environment tests (no network, no real installs).

Supports ``pip compile <in> -o <lock>``, ``venv <dir>``, ``pip sync <lock> --python <py>`` and
``tool run --from harbor==<v> [--with ...] harbor <args>``. Each call is appended to the JSON-lines
file named by ``FAKE_UV_LOG``. The "installed" harbor is a wrapper around ``fake_harbor.py``.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _wrapper(path: Path, target: Path, env: dict[str, str] | None = None) -> None:
    exports = "".join(f"{k}={v} " for k, v in (env or {}).items())
    path.write_text(f'#!/bin/sh\n{exports}exec "{sys.executable}" "{target}" "$@"\n')
    path.chmod(0o755)


def main(argv: list[str]) -> int:
    log = os.environ.get("FAKE_UV_LOG")
    if log:
        with open(log, "a") as fh:
            fh.write(json.dumps(argv) + "\n")
    if argv[:2] == ["pip", "compile"]:
        src, out = Path(argv[2]), Path(argv[argv.index("-o") + 1])
        reqs = [line.strip() for line in src.read_text().splitlines() if line.strip()]
        out.write_text("# resolved by fake uv\n" + "\n".join([*reqs, "fakedep==1.0  # via harbor"]) + "\n")
        return 0
    if argv[:1] == ["venv"]:
        venv = Path(argv[1])
        (venv / "bin").mkdir(parents=True, exist_ok=True)
        (venv / "bin" / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        (venv / "bin" / "python").chmod(0o755)
        return 0
    if argv[:2] == ["pip", "sync"]:
        lock = Path(argv[2])
        py = Path(argv[argv.index("--python") + 1])
        m = re.search(r"^harbor==(\S+)", lock.read_text(), re.MULTILINE)
        if not m:
            print("fake uv: no harbor in lock", file=sys.stderr)
            return 1
        _wrapper(py.parent / "harbor", HERE / "fake_harbor.py", {"FAKE_HARBOR_VERSION": m.group(1)})
        return 0
    if argv[:2] == ["tool", "run"]:
        spec = argv[argv.index("--from") + 1]
        version = spec.split("==", 1)[1]
        rest = argv[argv.index("--from") + 2 :]
        while rest and rest[0] == "--with":
            rest = rest[2:]
        if not rest or rest[0] != "harbor":
            print("fake uv: expected the harbor command", file=sys.stderr)
            return 2
        os.environ["FAKE_HARBOR_VERSION"] = version
        os.execv(sys.executable, [sys.executable, str(HERE / "fake_harbor.py"), *rest[1:]])
    print(f"fake uv: unsupported {argv}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
