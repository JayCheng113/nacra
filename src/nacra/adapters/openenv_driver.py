"""Run one OpenEnv episode against a running environment server (lab; runs in the OpenEnv venv).

The Nacra adapter starts this program once per trial with a JSON config file. It:

1. connects to the environment server with OpenEnv's own client (``GenericEnvClient``, one
   WebSocket session on ``/ws``; HTTP ``/step`` is stateless and useless for multi-step episodes);
2. builds the model's tools: one ``step`` function from ``GET /schema``'s action schema
   (``tools = "action"``), or one function per MCP tool from a ``list_tools`` step (``tools = "mcp"``);
3. loops: model (OpenAI SDK ``chat.completions`` with tools) -> action -> ``step`` until ``done``,
   ``max_turns`` or (``stop_on_final_answer``) a turn without a tool call;
4. streams every event to ``trajectory.jsonl`` while it runs (a crash or a timeout keeps what
   happened so far), then writes ``trajectory.json`` (OpenAI-format messages plus per-step
   observation, action, reward, done) and ``episode.json`` (facts only; the adapter grades them).

It reports facts, not verdicts: ``episode.json`` says how the episode ended (``ok``,
``env_error``, ``model_error``, ``malformed``, ``driver_error``) with the phase and the error.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

T0 = time.monotonic()


def _now() -> float:
    return round(time.monotonic() - T0, 3)


class Recorder:
    def __init__(self, out: Path) -> None:
        self.out = out
        self.fh = open(out / "trajectory.jsonl", "a", encoding="utf-8")
        self.steps: list[dict[str, Any]] = []

    def event(self, kind: str, **data: Any) -> dict[str, Any]:
        entry = {"t": _now(), "type": kind, **data}
        self.fh.write(json.dumps(entry, default=str) + "\n")
        self.fh.flush()
        if kind in ("step", "invalid_action", "final_answer"):
            self.steps.append(entry)
        return entry


def progress(msg: str) -> None:
    print(json.dumps({"progress": msg[:200]}), flush=True)


class Malformed(Exception):
    """The environment answered with data that is not an OpenEnv step result."""


def _check_result(where: str, result: Any) -> tuple[dict[str, Any], float | None, bool]:
    obs, reward, done = result.observation, result.reward, result.done
    if not isinstance(obs, dict):
        raise Malformed(f"{where}: observation is {type(obs).__name__}, not an object")
    if not isinstance(done, bool):
        raise Malformed(f"{where}: done is {done!r}, not a boolean")
    if reward is not None:
        if isinstance(reward, bool):
            reward = float(reward)
        if not isinstance(reward, (int, float)) or not math.isfinite(float(reward)):
            raise Malformed(f"{where}: reward is {reward!r}, not a finite number")
        reward = float(reward)
    return obs, reward, done


class FrameError(RuntimeError):
    """An OpenEnv error frame, kept whole (``GenericEnvClient`` raises a bare RuntimeError with only
    the message and code, dropping ``errors``, which is the only way to tell a bad action from a
    server that failed to validate its own observation: both arrive as VALIDATION_ERROR)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data if isinstance(data, dict) else {"message": str(data)}
        self.code = self.data.get("code")
        super().__init__(f"Server error: {self.data.get('message')} (code: {self.code})")


def _server_error_code(exc: BaseException) -> str | None:
    if isinstance(exc, FrameError):
        return exc.code
    text = str(exc)
    if isinstance(exc, RuntimeError) and text.startswith("Server error:") and "(code: " in text:
        return text.rsplit("(code: ", 1)[1].rstrip(")")
    return None


def _make_client(base_url: str, timeout: float) -> Any:
    from openenv.core.generic_client import GenericEnvClient
    from websockets.exceptions import ConnectionClosed

    class LabEnvClient(GenericEnvClient):
        async def _send_and_receive(self, message: dict[str, Any]) -> dict[str, Any]:
            try:
                await self._send(message)
            except ConnectionClosed:  # as upstream: an error frame may be queued before the close
                pass
            response = await self._receive()
            if response.get("type") == "error":
                raise FrameError(response.get("data", {}))
            return response

    return LabEnvClient(base_url=base_url, message_timeout_s=timeout).sync()


def _action_tool(schema: dict[str, Any]) -> dict[str, Any]:
    params = {k: v for k, v in schema.items() if k not in ("title", "description")}
    props = dict(params.get("properties", {}))
    props.pop("metadata", None)  # OpenEnv's Action base field, not for the model
    params["properties"] = props
    params["required"] = [r for r in params.get("required", []) if r in props]
    params.setdefault("type", "object")
    return {
        "type": "function",
        "function": {
            "name": "step",
            "description": schema.get("description") or "Take one action in the environment.",
            "parameters": params,
        },
    }


def _mcp_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for t in tools:
        out.append(
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": (t.get("description") or "")[:1000],
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
        )
    return out


def _scripted(act: Any, obs: dict[str, Any], tool_names: list[str]) -> Any:
    """A scripted policy's decision as an OpenAI ChatCompletion, so the loop treats it like a model."""
    from openai.types.chat import ChatCompletion

    choice = act(obs, tool_names)  # {"tool": name, "args": {...}} or None (a final answer)
    message: dict[str, Any] = {"role": "assistant", "content": None if choice else "done"}
    if choice:
        message["tool_calls"] = [
            {
                "id": f"call_script_{int(time.monotonic() * 1e6)}",
                "type": "function",
                "function": {"name": choice["tool"], "arguments": json.dumps(choice["args"])},
            }
        ]
    return ChatCompletion.model_validate(
        {
            "id": "scripted",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "scripted",
            "choices": [
                {"index": 0, "finish_reason": "tool_calls" if choice else "stop", "message": message}
            ],
        }
    )


def main() -> int:
    cfg = json.loads(Path(sys.argv[1]).read_text())
    out = Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    rec = Recorder(out)
    mode = cfg.get("tools", "action")
    max_turns = int(cfg.get("max_turns", 12))
    summary: dict[str, Any] = {
        "format": "openenv-lab-episode/1",
        "status": "ok",
        "phase": None,
        "error": None,
        "error_code": None,
        "http_status": None,
        "ended_by": None,
        "done": False,
        "truncated": False,
        "turns": 0,
        "valid_steps": 0,
        "invalid_actions": 0,
        "rewards": [],
        "final_reward": None,
        "return": 0.0,
        "saw_reward": False,
        "state": None,
        "model": cfg.get("model"),
        "tools_mode": mode,
    }
    messages: list[dict[str, Any]] = [{"role": "system", "content": cfg.get("instruction", "")}]
    env = None

    def finish() -> int:
        summary["duration_s"] = _now()
        (out / "trajectory.json").write_text(
            json.dumps(
                {
                    "format": "openenv-lab-trajectory/1",
                    "env": {"base_url": cfg["base_url"], "tools": mode, "reset": cfg.get("reset", {})},
                    "model": cfg.get("model"),
                    "messages": messages,
                    "steps": rec.steps,
                    "summary": {k: v for k, v in summary.items() if k != "state"},
                },
                default=str,
                indent=1,
            )
        )
        (out / "episode.json").write_text(json.dumps(summary, default=str, indent=1))
        progress(
            f"episode {summary['status']} ended_by={summary['ended_by']} reward={summary['final_reward']}"
        )
        return 0

    def fail(status: str, phase: str, exc: BaseException, **extra: Any) -> int:
        summary.update(
            status=status,
            phase=phase,
            ended_by="error",
            error=f"{type(exc).__name__}: {exc}"[:2000],
            **extra,
        )
        rec.event("error", status=status, phase=phase, error=summary["error"], **extra)
        return finish()

    # ------------------------------------------------------------------ the model endpoint
    import openai
    from openai import OpenAI

    script = None
    if cfg.get("policy") == "nop":
        script = lambda obs, tools: None  # noqa: E731  (acts never: the floor of the reward)
    elif cfg.get("policy") == "script":
        import importlib.util

        spec = importlib.util.spec_from_file_location("lab_policy", cfg["script_path"])
        mod = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(mod)
        script = mod.act
    key = os.environ.get(cfg.get("api_key_env") or "OPENAI_API_KEY") or "sk-test-FAKE-unused"
    llm = OpenAI(
        base_url=cfg["llm_base_url"],
        api_key=key,
        max_retries=int(cfg.get("model_max_retries", 1)),
        timeout=float(cfg.get("model_timeout_s", 60)),
    )

    # ------------------------------------------------------------------ the environment
    import httpx
    from openenv.core.env_client import SessionLostError

    phase = "schema"
    try:
        schema = httpx.get(cfg["base_url"].rstrip("/") + "/schema", timeout=30).json()
        action_fields = set((schema.get("action") or {}).get("properties", {}))
        if mode == "mcp":
            action_fields |= {"type", "tool_name", "arguments"}
        phase = "connect"
        env = _make_client(cfg["base_url"], float(cfg.get("env_message_timeout_s", 60)))
        env.__enter__()
        phase = "reset"
        first = env.reset(**cfg.get("reset", {}))
        obs, _placeholder_reward, done = _check_result("reset", first)  # reset's reward is a placeholder
        rec.event("reset", observation=obs, done=done, reward_ignored=_placeholder_reward)
        if mode == "mcp":
            phase = "list_tools"
            listed = env.step({"type": "list_tools"})
            lobs, _, _ = _check_result("list_tools", listed)
            tools = _mcp_tools(lobs.get("tools", []))
            rec.event("list_tools", tools=[t["function"]["name"] for t in tools])
        else:
            tools = [_action_tool(schema["action"])]
    except Malformed as exc:
        return fail("malformed", phase, exc)
    except Exception as exc:
        code = _server_error_code(exc)
        return fail("env_error", phase, exc, error_code=code)

    messages.append({"role": "user", "content": json.dumps(obs, default=str)})
    obs_for_script = obs
    progress(f"reset ok; {len(tools)} tool(s)")
    last_done = done
    try:
        while summary["turns"] < max_turns and not last_done:
            summary["turns"] += 1
            turn = summary["turns"]
            phase = "model"
            try:
                if script is not None:  # oracle (solution/policy.py) or nop: no model call
                    resp = _scripted(script, obs_for_script, [t["function"]["name"] for t in tools])
                else:
                    resp = llm.chat.completions.create(
                        model=cfg["model"], messages=messages, tools=tools, tool_choice="auto"
                    )
            except openai.APIStatusError as exc:
                return fail("model_error", "model", exc, http_status=exc.status_code)
            except openai.APIConnectionError as exc:  # includes timeouts
                return fail("model_error", "model", exc, http_status=None)
            msg = resp.choices[0].message
            rec.event(
                "model",
                turn=turn,
                content=msg.content,
                tool_calls=[c.model_dump() for c in (msg.tool_calls or [])],
            )
            calls = msg.tool_calls or []
            if not calls:
                messages.append({"role": "assistant", "content": msg.content or ""})
                if cfg.get("stop_on_final_answer"):
                    rec.event("final_answer", turn=turn, content=msg.content)
                    summary["ended_by"] = "final_answer"
                    break
                summary["invalid_actions"] += 1
                rec.event("invalid_action", turn=turn, reason="no tool call")
                messages.append({"role": "user", "content": "Call a tool to act in the environment."})
                continue
            call = calls[0]  # one action per turn
            messages.append({"role": "assistant", "content": msg.content, "tool_calls": [call.model_dump()]})
            try:
                args = json.loads(call.function.arguments or "{}")
            except ValueError as exc:
                summary["invalid_actions"] += 1
                rec.event("invalid_action", turn=turn, reason=f"arguments are not JSON: {exc}")
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps({"error": "arguments are not JSON"}),
                    }
                )
                continue
            if mode == "mcp":
                action = {"type": "call_tool", "tool_name": call.function.name, "arguments": args}
            else:
                action = args
            phase = "step"
            try:
                result = env.step(action)
            except RuntimeError as exc:
                code = _server_error_code(exc)
                if code == "VALIDATION_ERROR":
                    errors = exc.data.get("errors") or [] if isinstance(exc, FrameError) else []
                    locs = [str((e.get("loc") or [""])[0]) for e in errors if isinstance(e, dict)]
                    if locs and not all(loc in action_fields for loc in locs):
                        # the server failed to validate its *own* observation (e.g. loc ["reward"])
                        raise Malformed(
                            f"step {turn}: the server rejected its own observation: {errors}"[:1500]
                        )
                    # the model's action is invalid: its failure, counted
                    summary["invalid_actions"] += 1
                    rec.event(
                        "invalid_action", turn=turn, action=action, reason=str(exc)[:300], errors=errors
                    )
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "content": json.dumps({"error": str(exc)[:500], "errors": errors}, default=str),
                        }
                    )
                    continue
                if code is None:
                    raise
                return fail("env_error", "step", exc, error_code=code)
            sobs, reward, last_done = _check_result(f"step {turn}", result)
            summary["valid_steps"] += 1
            if reward is not None:
                summary["saw_reward"] = True
                summary["rewards"].append(reward)
                summary["return"] = round(summary["return"] + reward, 9)
            summary["final_reward"] = reward
            rec.event("step", turn=turn, action=action, observation=sobs, reward=reward, done=last_done)
            progress(f"turn {turn} reward={reward} done={last_done}")
            messages.append(
                {"role": "tool", "tool_call_id": call.id, "content": json.dumps(sobs, default=str)}
            )
            obs_for_script = sobs
        if summary["ended_by"] is None:
            summary["ended_by"] = "done" if last_done else "max_turns"
        summary["done"] = bool(last_done)
        summary["truncated"] = summary["ended_by"] == "max_turns"
        phase = "state"
        try:
            state = env.state()
            summary["state"] = state if isinstance(state, dict) else str(state)
        except Exception as exc:  # the episode is over; a missing state is only a note
            rec.event("note", phase="state", error=f"{type(exc).__name__}: {exc}"[:500])
    except Malformed as exc:
        return fail("malformed", phase, exc)
    except (SessionLostError, ConnectionError, OSError, TimeoutError) as exc:
        return fail("env_error", phase, exc)
    except Exception as exc:
        if type(exc).__module__.startswith("websockets"):
            return fail("env_error", phase, exc)
        rec.event("traceback", text=traceback.format_exc()[-4000:])
        return fail("driver_error", phase, exc)
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    return finish()


if __name__ == "__main__":
    sys.exit(main())
