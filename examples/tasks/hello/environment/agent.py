"""A toy "agent" for the command harness: it reads the task, answers, checks itself, writes result.json.

The command harness runs this program in the staged (read-only) task directory with NACRA_TASK_DIR,
NACRA_OUTPUT_DIR, NACRA_TRIAL_ID, NACRA_MODEL and the other NACRA_* variables set. A real arm
would ask its model here; this one always answers "hello". Everything it writes to
$NACRA_OUTPUT_DIR ends up in the trial's rollout bundle.
"""

import json
import os
import pathlib
import subprocess
import sys

task = pathlib.Path(os.environ["NACRA_TASK_DIR"])
out = pathlib.Path(os.environ["NACRA_OUTPUT_DIR"])
out.mkdir(parents=True, exist_ok=True)

instruction = (task / "instruction.md").read_text(encoding="utf-8")
answer = out / "answer.txt"
answer.write_text("hello\n", encoding="utf-8")
(out / "trajectory.json").write_text(
    json.dumps({"steps": [{"role": "user", "text": instruction}, {"role": "agent", "text": "hello"}]}),
    encoding="utf-8",
)

# The task's own check (tests/) decides whether the answer passes.
check = subprocess.run([sys.executable, str(task / "tests" / "check.py"), str(answer)], check=False)
passed = check.returncode == 0

# result.json is the whole contract of the command harness: status, passed, reward and metrics.
result = {
    "status": "completed",
    "passed": passed,
    "reward": 1.0 if passed else 0.0,
    "metrics": {"model": os.environ.get("NACRA_MODEL")},
}
(out / "result.json").write_text(json.dumps(result), encoding="utf-8")
