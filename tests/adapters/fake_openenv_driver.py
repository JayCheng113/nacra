"""A stand-in for ``openenv_driver.py`` (the OpenEnv episode driver) used by the adapter tests.

The OpenEnv adapter starts it as ``<python> -I fake_openenv_driver.py <driver-config.json>``. The
scenario comes from the task's ``[episode.reset]`` table, which the adapter copies into the
config's ``reset``: the real driver passes those kwargs to the environment's ``reset``, this one
reads ``scenario`` (and, for ``episode``, ``episode_file``: the ``episode.json`` to write) from them.

It never talks to a model. It checks that the environment server the adapter started answers
``/health`` and records what it saw in ``seen.json`` (the names of its environment variables and
whether the API key variable reached it; never values).
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
import time
import urllib.request
from pathlib import Path


def main() -> int:
    cfg = json.loads(Path(sys.argv[1]).read_text())
    out = Path(cfg["out_dir"])
    reset = cfg.get("reset", {})
    scenario = reset.get("scenario", "ok")
    try:
        with urllib.request.urlopen(cfg["base_url"] + "/health", timeout=5) as r:
            health = r.status
    except OSError as exc:
        health = f"{type(exc).__name__}"
    key_env = cfg.get("api_key_env")
    (out / "seen.json").write_text(
        json.dumps(
            {
                "health": health,
                "env_names": sorted(os.environ),
                "api_key_present": bool(key_env and os.environ.get(key_env)),
                "policy": cfg.get("policy"),
                "episode_id": reset.get("episode_id"),
            }
        )
    )
    print(json.dumps({"progress": f"episode starting ({scenario})"}), flush=True)

    if scenario == "sleep":
        with open(out / "trajectory.jsonl", "a") as fh:
            fh.write(json.dumps({"t": 0.1, "type": "step", "reward": 0.0}) + "\n")
        time.sleep(60)
        return 0
    if scenario == "crash":
        print("Traceback (most recent call last): boom", file=sys.stderr)
        return 3

    if reset.get("kill_server"):  # the environment server dies mid-episode
        with contextlib.suppress(OSError):
            urllib.request.urlopen(cfg["base_url"] + "/die", timeout=5).close()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:  # report only once the server is really gone
            try:
                urllib.request.urlopen(cfg["base_url"] + "/health", timeout=1).close()
            except OSError:
                break
            time.sleep(0.05)
        time.sleep(0.3)

    if scenario == "episode":  # write the episode.json the test prepared
        episode = json.loads(Path(reset["episode_file"]).read_text())
    else:  # ok: a two-step episode that reached done with a final reward of 1.0
        episode = {
            "status": "ok",
            "ended_by": "done",
            "done": True,
            "turns": 2,
            "valid_steps": 2,
            "invalid_actions": 0,
            "rewards": [0.5, 1.0],
            "final_reward": 1.0,
            "return": 1.5,
            "saw_reward": True,
            "state": {"step_count": 2, "episode_id": reset.get("episode_id")},
        }
    steps = int(episode.get("valid_steps", 0))
    with open(out / "trajectory.jsonl", "a") as fh:
        for i in range(steps):
            fh.write(json.dumps({"t": i, "type": "step", "reward": None}) + "\n")
    (out / "trajectory.json").write_text(json.dumps({"format": "openenv-lab-trajectory/1", "steps": []}))
    (out / "episode.json").write_text(json.dumps(episode))
    print(json.dumps({"progress": f"episode {episode.get('status')}"}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
