"""Round-7 task texts through the control plane: [metadata] label refusals (C17) and the workspace
warnings that send agents to a file version (C29)."""

from __future__ import annotations

from pathlib import Path

import pytest
from control_fakes import ALICE, DEFAULT_FILES, Env

from nacra.core.errors import InvalidRequest
from nacra.tasks import GitTaskStore


@pytest.fixture
def genv(env: Env) -> Env:
    """``env`` with the real git task store."""
    store = GitTaskStore(env.plane.config.tasks_repo, clock=env.clock, reflink=None)
    store.init()
    env.plane.components.tasks = store
    return env


def _write_task(root: Path, **files: str) -> Path:
    for rel, text in {**DEFAULT_FILES, **files}.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def test_commit_with_an_esc_label_is_invalid_with_field_label(genv: Env, tmp_path: Path) -> None:
    """R7-MCP-3 (C17): a one-line [metadata] value with an ESC stays refused, as `invalid` with
    field 'label' (AGENTS.md item 4); a multi-line one is no label: the commit lands and warns."""
    api = genv.api(ALICE)
    api.task_import("t1", str(_write_task(tmp_path / "t1")), genv.op())
    ws = api.workspace_open("t1", genv.op()).result
    toml = Path(ws.path) / "task.toml"
    toml.write_text('[metadata]\nsuite = "toy"\nnote = "red\\u001b[31m"\n')
    with pytest.raises(InvalidRequest) as info:
        api.workspace_commit(ws.id, "esc", ws.base_commit, genv.op())
    assert info.value.details["field"] == "label" and info.value.details["label"] == "note"
    assert "at character 4 of its value" in info.value.message
    toml.write_text('[metadata]\nsuite = "toy"\nnote = """\nA description\nover two lines\n"""\n')
    done = api.workspace_commit(ws.id, "multi-line note", ws.base_commit, genv.op())
    assert any("'note' (holds a line break, and a label is one line)" in w for w in done.warnings)
    assert "note" not in api.task_get("t1").task.labels


def test_kept_file_warning_does_not_point_at_task_get(genv: Env, tmp_path: Path, monkeypatch) -> None:
    """R7-MCP-2 (C29, owner default: no new tool): the write-back's kept-file warning sent agents to
    task_get for the head's version of a file, and the rebase warning to a commit id, but no MCP
    tool returns file contents. Both now say so and who can read it (a human, with git), and the
    kept-file warning says how an agent can start from the head's files."""
    api = genv.api(ALICE)
    src = _write_task(tmp_path / "t1", **{"data.bin": "\x00base\n", "agent.py": "print(1)\n"})
    first = api.task_import("t1", str(src), genv.op()).result
    ws = api.workspace_open("t1", genv.op()).result
    (Path(ws.path) / "data.bin").write_bytes(b"\x00mine\n")
    (src / "data.bin").write_bytes(b"\x00theirs\n")
    head = api.task_import("t1", str(src), genv.op(), if_base=first.commit).result
    store = genv.plane.components.tasks
    real_sync = store.sync_workspace_files
    monkeypatch.setattr(store, "sync_workspace_files", lambda w: [*real_sync(w), "agent.py"])
    rebased = api.workspace_rebase(ws.id, genv.op())
    [unmerged] = [w for w in rebased.warnings if "could not be merged" in w]
    assert f"show {head.commit}:tasks/t1/<path>" in unmerged and "No MCP tool reads a file" in unmerged
    [kept] = [w for w in rebased.warnings if "were left as you edited them" in w]
    assert "task_get /" not in kept and "nacra task get" not in kept
    assert "No MCP tool reads a file at a version" in kept
    assert "workspace_close and workspace_open again" in kept
    assert f"show {head.commit}:tasks/t1/<path>" in kept


def test_workspace_rebase_description_says_no_tool_reads_the_head_version() -> None:
    from nacra.mcp.tools import TOOL_DETAILS

    text = " ".join(TOOL_DETAILS["workspace_rebase"].split())
    assert "which no tool here reads (a human can, with git)" in text and "task_get" not in text
