"""A stand-in for NeMo Gym's ``gym eval run`` used by the NeMo Gym adapter tests.

The adapter runs ``<gym venv>/bin/gym eval run ... --output <out>/nemogym/rollouts.jsonl ++k=v ...``.
The scenario is the ``++fake.scenario=<name>`` override (an arm's ``harness.options.overrides``
entry); the resources server's port comes from the adapter's own port override. Each scenario
writes what Gym 0.7.0 writes in that situation: a rollout row, a failure-sidecar row, or log lines
only. ``seen.json`` records the argv and whether the policy key variable reached the process.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path


def _arg(argv: list[str], flag: str) -> str:
    return argv[argv.index(flag) + 1]


def _override(argv: list[str], key: str) -> str | None:
    for a in argv:
        if a.lstrip("+").startswith(key + "="):
            return a.split("=", 1)[1]
    return None


def _row(reward: object, **extra: object) -> dict:
    row = {
        "responses_create_params": {
            "input": [{"role": "user", "content": "Which answer? A or B"}],
            "tools": [{"type": "function", "name": "lookup"}],
        },
        "response": {
            "output": [
                {"type": "function_call", "name": "lookup", "arguments": "{}", "call_id": "c1"},
                {"type": "function_call_output", "call_id": "c1", "output": "B is right"},
                {"type": "message", "content": [{"type": "output_text", "text": "B"}]},
            ],
            "usage": {"input_tokens": 12, "output_tokens": 3},
        },
        "reward": reward,
        "reward_components": {"accuracy": reward if isinstance(reward, float) else 0.0},
        "expected_answer": "B",
        "extracted_answer": "B",
        "_ng_task_index": 0,
        "_ng_rollout_index": 0,
    }
    row.update(extra)
    return row


def main() -> int:
    argv = sys.argv[1:]
    assert argv[:2] == ["eval", "run"], argv
    output = Path(_arg(argv, "--output"))
    failures = output.with_name("rollouts_failures.jsonl")
    scenario = _override(argv, "fake.scenario") or "ok"
    rs_port = next(a.split("=", 1)[1] for a in argv if ".resources_servers." in a and ".port=" in a)
    model_url = _arg(argv, "--model-url").rstrip("/")
    key_env = next(a for a in argv if a.startswith("++policy_api_key=")).split("${oc.env:", 1)[1].rstrip("}")
    (output.parent / "seen.json").write_text(
        json.dumps({"argv": argv, "key_present": bool(os.environ.get(key_env)), "scenario": scenario})
    )

    def write(path: Path, *rows: dict) -> None:
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def fail(message: str, **extra: object) -> None:
        write(failures, {"_ng_failure_class": "agent_run_error", "_ng_failure_message": message, **extra})

    print(f"head server on {_override(argv, 'head_server.port')}", flush=True)
    if scenario == "ok":
        write(output, _row(1.0))
    elif scenario == "partial":
        write(output, _row(0.5))
    elif scenario == "masked":
        write(
            output, _row(0.0, mask_sample=True, failure_kind="judge_refused", failure_reason="judge said no")
        )
    elif scenario == "nan":
        write(output, _row(float("nan")))
    elif scenario == "two_rows":
        write(output, _row(1.0), _row(0.0))
    elif scenario == "model_fail":
        print(f"[upstream_request_failed] POST url={model_url}/chat/completions status=503", flush=True)
        fail("agent /run failed", _ng_failure_http_status=500)
    elif scenario == "verifier_fail":
        print(f"[upstream_request_failed] POST url=http://127.0.0.1:{rs_port}/verify status=500", flush=True)
        fail("agent /run failed", _ng_failure_http_status=500)
    elif scenario == "resources_down":
        fail(f"Cannot connect to host 127.0.0.1:{rs_port} ssl:default [Connect call failed]")
    elif scenario == "terminal_fail":
        write(
            failures,
            {
                "_ng_failure_class": "agent_timeout",
                "_ng_failure_terminal": True,
                "_ng_failure_message": "slow",
            },
        )
    elif scenario in ("server_died", "server_died_flaky"):
        if scenario == "server_died":
            print("ModuleNotFoundError: No module named 'mcqa_extras'", file=sys.stderr, flush=True)
        print("Process `mcqa` finished unexpectedly!", flush=True)
        return 1
    elif scenario == "model_never_ready":
        print(f"model endpoint {model_url} never answered within 30s", flush=True)
        return 1
    elif scenario == "exit_silently":
        return 2
    elif scenario == "hang":

        def on_sigint(_signum, _frame):
            (output.parent / "got-sigint").write_text("1")
            sys.exit(130)

        signal.signal(signal.SIGINT, on_sigint)
        time.sleep(60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
