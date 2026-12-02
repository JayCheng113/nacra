"""The check of the hello task: passes (exit 0) when the answer file says hello."""

import pathlib
import sys

answer = pathlib.Path(sys.argv[1]).read_text(encoding="utf-8").strip().lower()
sys.exit(0 if answer == "hello" else 1)
