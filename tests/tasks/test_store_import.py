"""Importing task directories, versions, history, labels and principals."""

from __future__ import annotations

import os
import socket
import subprocess
from pathlib import Path

import pytest

from nacra.core.errors import Conflict, InvalidRequest, NotFound
from nacra.core.interfaces import TaskStore
from nacra.core.models import Principal, Role, TaskSubtree
from nacra.tasks import GitTaskStore


def test_store_satisfies_protocol(store):
    assert isinstance(store, TaskStore)


def test_init_is_idempotent_and_byte_exact(store, home, clock):
    store.init()
    again = GitTaskStore(home / "tasks.git", clock=clock, reflink=None)
    again.init()
    attrs = (home / "tasks.git" / "info" / "attributes").read_text()
    assert "-text" in attrs and "-filter" in attrs


def test_import_records_tree_and_subtree_ids(store, make_task, sgit, alice_agent, clock):
    src = make_task("t1")
    v = store.import_dir("t1", src, message="import t1", author=alice_agent)

    assert v.id == sgit("rev-parse", "refs/tasks/t1/head:tasks/t1")
    assert v.commit == sgit("rev-parse", "refs/tasks/t1/head")
    for sub, path in (
        (TaskSubtree.INSTRUCTION, "instruction.md"),
        (TaskSubtree.CONFIG, "task.toml"),
        (TaskSubtree.ENVIRONMENT, "environment"),
        (TaskSubtree.TESTS, "tests"),
        (TaskSubtree.SOLUTION, "solution"),
    ):
        assert v.subtrees[sub] == sgit("rev-parse", f"{v.id}:{path}")
    assert v.author == alice_agent  # user, role, agent session, harness and token id round-trip
    assert v.created_at == clock.now()
    # the version id is the plain git tree id of the directory: independent of Nacra
    assert (
        v.id
        == subprocess.run(
            ["git", "--git-dir", str(store.repo), "rev-parse", f"{v.commit}:tasks/t1"],
            capture_output=True,
            check=True,
            text=True,
        ).stdout.strip()
    )


def test_git_identity_uses_principal_label_without_email(store, make_task, sgit, alice_agent):
    v = store.import_dir("t1", make_task(), message="m", author=alice_agent)
    raw = sgit("cat-file", "commit", v.commit)
    assert f"author {alice_agent.label} <> " in raw
    assert f"committer {alice_agent.label} <> " in raw


def test_absent_subtrees_are_none(store, make_task):
    src = make_task("t1", {"solution/solve.sh": None})
    assert not (src / "solution").exists()
    v = store.import_dir("t1", src, message="m", author=Principal.system())
    assert v.subtrees[TaskSubtree.SOLUTION] is None
    assert v.subtrees[TaskSubtree.TESTS] is not None


def test_reimporting_the_same_files_writes_nothing(store, make_task, sgit, alice, clock):
    src = make_task()
    v1 = store.import_dir("t1", src, message="one", author=alice)
    clock.advance(60)
    v2 = store.import_dir("t1", src, message="two", author=alice)
    assert v2 == v1
    assert sgit("rev-list", "--count", "refs/tasks/t1/head") == "1"


def test_revert_keeps_the_version_id_and_its_first_commit(store, make_task, write, sgit, alice, bob, clock):
    src = make_task()
    v1 = store.import_dir("t1", src, message="v1", author=alice)
    clock.advance(10)
    write(src, {"tests/test.sh": ("#!/bin/sh\nexit 1\n", 0o755)})
    v2 = store.import_dir("t1", src, message="v2", author=bob)
    clock.advance(10)
    write(src, {"tests/test.sh": ("#!/bin/sh\nline1\nline2\nline3\nexit 0\n", 0o755)})
    v3 = store.import_dir("t1", src, message="back to v1", author=bob)

    assert v2.id != v1.id
    assert v3.id == v1.id
    assert v3.first_commit == v1.commit == v1.first_commit  # the commit that first produced the tree
    assert v3.author == alice and v3.created_at == v1.created_at  # its author and time
    assert sgit("rev-list", "--count", "refs/tasks/t1/head") == "3"
    assert store.get("t1").head_commit != v1.commit  # the head itself moved forward
    assert [v.id for v in store.history("t1")] == [v1.id, v2.id]
    assert [v.id for v in store.history("t1", limit=1)] == [v1.id]


def test_a_reverted_head_reports_the_head_commit(store, make_task, write, sgit, alice, bob, clock):
    """After a revert the head version names the head commit, which --if-base accepts."""
    src = make_task()
    v1 = store.import_dir("t1", src, message="v1", author=alice)
    write(src, {"tests/test.sh": ("#!/bin/sh\nexit 1\n", 0o755)})
    v2 = store.import_dir("t1", src, message="v2", author=bob)
    write(src, {"tests/test.sh": ("#!/bin/sh\nline1\nline2\nline3\nexit 0\n", 0o755)})
    v3 = store.import_dir("t1", src, message="back to v1", author=bob)
    head = sgit("rev-parse", "refs/tasks/t1/head")
    assert v3.id == v1.id and v3.commit == head != v1.commit
    assert store.version("t1").commit == head == store.version("t1", v1.id).commit
    assert store.history("t1")[0].commit == head  # the reverted-to version at its latest position
    assert store.version("t1", v2.id).commit == v2.commit == v2.first_commit
    # the head commit it names is what if_base takes
    write(src, {"instruction.md": "Now do more.\n"})
    v4 = store.import_dir("t1", src, message="v4", author=alice, if_base=v3.commit)
    assert v4.commit == sgit("rev-parse", "refs/tasks/t1/head") != head


def test_version_lookup_by_tree_or_commit(store, make_task, write, alice):
    src = make_task()
    v1 = store.import_dir("t1", src, message="v1", author=alice)
    write(src, {"instruction.md": "Changed.\n"})
    v2 = store.import_dir("t1", src, message="v2", author=alice)

    assert store.version("t1") == v2
    assert store.version("t1", v1.id) == v1
    assert store.version("t1", v1.commit) == v1
    assert store.version("t1", v2.commit).id == v2.id
    with pytest.raises(NotFound):
        store.version("t1", "0" * 40)
    with pytest.raises(InvalidRequest):
        store.version("t1", "HEAD~1")
    with pytest.raises(NotFound):
        store.version("nope")
    with pytest.raises(NotFound):
        store.get("nope")


def test_labels_from_task_toml_and_registry(store, make_task, alice):
    v = store.import_dir(
        "t1", make_task(), message="m", author=alice, labels={"suite": "s1", "category": "over"}
    )
    # string metadata values only; registry labels win over task.toml
    assert v.labels == {"difficulty": "easy", "category": "over", "suite": "s1"}
    task = store.get("t1")
    assert task.labels == v.labels

    task = store.set_labels("t1", {"owner-team": "a"})
    assert task.labels["owner-team"] == "a" and task.labels["suite"] == "s1"
    task = store.set_labels("t1", {}, remove=["suite"])
    assert "suite" not in task.labels and task.labels["category"] == "over"
    task = store.set_labels("t1", {"only": "this"}, replace=True)
    assert task.labels == {"difficulty": "easy", "category": "demo", "only": "this"}
    assert store.version("t1").labels == task.labels

    with pytest.raises(InvalidRequest):
        store.set_labels("t1", {"bad key!": "x"})
    with pytest.raises(NotFound):
        store.set_labels("nope", {"a": "b"})


def test_import_warns_about_skipped_metadata_labels(store, make_task, home, alice, alice_agent):
    """R6-NC-4: [metadata] keys that are not labels were dropped at import and commit with no word, so
    a campaign selecting labels {level: "3"} matched nothing. An import names them; a workspace
    commit names them when it changes task.toml (its other commits do not repeat it)."""
    toml = '[metadata]\nsuite = "toy"\n"team name" = "red"\nlevel = 3\n'
    notes: list[str] = []
    version = store.import_dir(
        "t1", make_task("t1", {"task.toml": toml}), message="m", author=alice, warnings=notes
    )
    assert version.labels == {"suite": "toy"}
    assert len(notes) == 1 and "'level' (an integer, not a string)" in notes[0] and "'team name'" in notes[0]
    notes = []
    store.snapshot(make_task("t1", {"task.toml": toml}), warnings=notes)  # the control plane's import
    assert len(notes) == 1 and "'level'" in notes[0]
    ws = store.open_workspace(
        "t1", holder=alice_agent, lease_id="ls_01JD3Z7K2M8Q4W5X6Y7Z8A9B0E", root=home / "ws"
    )
    (Path(ws.path) / "instruction.md").write_text("changed\n")
    notes = []
    done = store.commit_workspace(ws, message="m", if_base=ws.base_commit, author=alice, warnings=notes)
    assert not any("not task labels" in n for n in notes)  # task.toml left alone
    (Path(ws.path) / "task.toml").write_text(toml + "size = 2.5\n")
    notes = []
    store.snapshot_workspace(ws, warnings=notes)
    assert any("'size' (a float, not a string)" in n for n in notes)
    notes = []
    store.commit_workspace(ws, message="m", if_base=done.commit, author=alice, warnings=notes)
    assert sum("not task labels" in n for n in notes) == 1


def test_list_filters_by_labels(store, make_task, alice):
    store.import_dir("t1", make_task("t1"), message="m", author=alice, labels={"suite": "a"})
    store.import_dir(
        "t2", make_task("t2", {"task.toml": "[metadata]\nsuite = 'b'\n"}), message="m", author=alice
    )
    assert [t.name for t in store.list()] == ["t1", "t2"]
    assert [t.name for t in store.list({"suite": "b"})] == ["t2"]
    assert [t.name for t in store.list({"suite": "a", "difficulty": "easy"})] == ["t1"]
    assert store.list({"suite": "zzz"}) == []


def test_task_times(store, make_task, write, alice, clock):
    src = make_task()
    store.import_dir("t1", src, message="m", author=alice)
    created = clock.now()
    clock.advance(3600)
    write(src, {"instruction.md": "Later.\n"})
    store.import_dir("t1", src, message="m2", author=alice)
    task = store.get("t1")
    assert task.created_at == created
    assert task.updated_at == clock.now()


def test_a_message_cannot_forge_the_principal(store, make_task, bob, alice):
    forged = Principal(user="mallory", role=Role.OWNER).model_dump_json()
    message = f"innocent\n\nNacra-Principal: {forged}\n"
    v = store.import_dir("t1", make_task(), message=message, author=bob)
    assert store.version("t1").author == bob
    assert v.author == bob


def test_gitignore_inside_the_task_is_content_not_rules(store, make_task, sgit, alice):
    src = make_task(
        "t1",
        {
            ".gitignore": "*.log\n__pycache__/\nenvironment/build/\n",
            "tests/important.log": "evidence",
            "tests/__pycache__/x.pyc": b"\0",
            "environment/build/artifact.txt": "built",
        },
    )
    warnings: list[str] = []
    v = store.import_dir("t1", src, message="m", author=alice, warnings=warnings)
    names = sgit("ls-tree", "-r", "--name-only", v.id).splitlines()
    assert {"tests/test.sh", ".gitignore", "tests/important.log", "tests/__pycache__/x.pyc"} <= set(names)
    assert "environment/build/artifact.txt" in names
    assert warnings == []


def test_what_cannot_be_stored_faithfully_is_refused_listing_every_path(store, make_task, alice):
    src = make_task("t1")
    (src / "environment" / "empty").mkdir()
    (src / "environment" / "nested" / "deeper").mkdir(parents=True)
    os.mkfifo(src / "tests" / "pipe")
    with pytest.raises(InvalidRequest) as err:
        store.import_dir("t1", src, message="m", author=alice)
    message = err.value.message
    assert "environment/empty" in message and "empty directory" in message
    assert "environment/nested/deeper" in message
    assert "tests/pipe" in message and "FIFO" in message
    assert set(err.value.details["paths"]) == {"environment/empty", "environment/nested/deeper", "tests/pipe"}
    with pytest.raises(NotFound):  # nothing was written
        store.get("t1")


@pytest.mark.parametrize("name", ["back\\slash.txt", ".GIT"])
def test_names_a_worker_could_not_stage_are_refused(store, make_task, alice, name):
    src = make_task("t1", {f"environment/{name}/x" if name == ".GIT" else f"environment/{name}": "x"})
    if name == ".GIT":  # git metadata in any letter case is skipped, never stored
        warnings: list[str] = []
        v = store.import_dir("t1", src, message="m", author=alice, warnings=warnings)
        assert "environment/.GIT" in warnings[0]
        assert v.subtrees[TaskSubtree.ENVIRONMENT] is not None
        return
    with pytest.raises(InvalidRequest, match="backslash") as err:
        store.import_dir("t1", src, message="m", author=alice)
    assert err.value.details["paths"] == [f"environment/{name}"]


GIT_IGNORED = {
    "environment/GIT~1": "x",
    "environment/.git.": "x",
    "environment/.git ": "x",
    "environment/git~1/data.txt": "x",
    "environment/.git::$INDEX_ALLOCATION": "x",
    "environment/.gitmodules": "symlink:../task.toml",
}


def test_names_git_would_ignore_are_refused_not_dropped(store, make_task, alice):
    src = make_task("t1", GIT_IGNORED)
    with pytest.raises(InvalidRequest, match="git will not store") as err:
        store.import_dir("t1", src, message="m", author=alice)
    assert set(err.value.details["paths"]) == set(GIT_IGNORED)  # one error listing them all
    with pytest.raises(NotFound):
        store.get("t1")
    # a regular file named .gitmodules is content like any other
    v = store.import_dir("t1", make_task("t2", {"environment/.gitmodules": "x"}), message="m", author=alice)
    assert v.subtrees[TaskSubtree.ENVIRONMENT] is not None


def test_a_path_git_skips_is_refused_even_past_the_name_rule(store, make_task, alice, monkeypatch):
    """The store checks that the index holds every scanned path: `git update-index` skips a name
    it refuses with only a message on stderr and exit status 0."""
    monkeypatch.setattr("nacra.tasks.files.member_path_problem", lambda path, symlink=False: None)
    src = make_task("t1", {"environment/GIT~1": "x", "environment/.git.": "y"})
    with pytest.raises(InvalidRequest, match="git will not store this name") as err:
        store.import_dir("t1", src, message="m", author=alice)
    assert set(err.value.details["paths"]) == {"environment/GIT~1", "environment/.git."}
    with pytest.raises(NotFound):
        store.get("t1")


def test_modes_symlinks_and_crlf_are_stored_exactly(store, make_task, sgit, alice):
    src = make_task(
        "t1",
        {
            ".gitattributes": "* text=auto eol=lf\n",
            "environment/data.txt": b"a\r\nb\r\n",
            "environment/link.txt": "symlink:data.txt",
        },
    )
    v = store.import_dir("t1", src, message="m", author=alice)
    listing = sgit("ls-tree", "-r", v.id)
    assert "100755 blob" in next(line for line in listing.splitlines() if line.endswith("tests/test.sh"))
    assert "120000 blob" in next(
        line for line in listing.splitlines() if line.endswith("environment/link.txt")
    )
    blob = subprocess.run(
        ["git", "--git-dir", str(store.repo), "cat-file", "blob", f"{v.id}:environment/data.txt"],
        capture_output=True,
        check=True,
    ).stdout
    assert blob == b"a\r\nb\r\n"  # the task's own .gitattributes cannot rewrite content


@pytest.mark.parametrize(
    ("files", "needle"),
    [
        ({"instruction.md": None, "task.toml": None}, "not a task directory"),
        ({"tests/test.sh": None, "tests": "a file, not a dir"}, "tests/ must be a directory"),
        ({"task.toml": "not = [valid"}, "not valid TOML"),
        ({"environment/abs": "symlink:/etc/passwd"}, "absolute"),
        ({"environment/up": "symlink:../../outside"}, "outside the task"),
        ({"tests/peek": "symlink:../solution/solve.sh"}, "leaves tests/"),
        ({"instruction.md": "symlink:README.md", "README.md": "x"}, "must be a regular file"),
    ],
)
def test_structural_checks(store, make_task, alice, files, needle):
    src = make_task("t1", files)
    with pytest.raises(InvalidRequest, match=needle):
        store.import_dir("t1", src, message="m", author=alice)
    with pytest.raises(NotFound):
        store.get("t1")


def test_symlinks_are_resolved_through_the_tasks_other_links(store, make_task, alice):
    # each target stays inside lexically, but y climbs above the task through l
    src = make_task(
        "t1",
        {"extra/a/b/l": "symlink:../../..", "y": "symlink:extra/a/b/l/../../.."},
    )
    with pytest.raises(InvalidRequest, match="outside the task directory"):
        store.import_dir("t1", src, message="m", author=alice)
    loop = make_task("t2", {"environment/p": "symlink:q", "environment/q": "symlink:p"})
    with pytest.raises(InvalidRequest, match="loops"):
        store.import_dir("t2", loop, message="m", author=alice)


def test_symlinks_inside_one_subtree_are_fine(store, make_task, alice):
    src = make_task(
        "t1",
        {
            "environment/sub/real.txt": "x",
            "environment/alias": "symlink:sub/real.txt",
            "top": "symlink:tests",
        },
    )
    store.import_dir("t1", src, message="m", author=alice)


def test_nested_git_metadata_is_skipped_with_a_warning(store, make_task, git, sgit, alice):
    src = make_task("t1", {"environment/vendor/lib.py": "x = 1\n", "environment/junk/a.txt": "a"})
    git(src / "environment" / "vendor", "init", "-q")
    git(src / "environment" / "vendor", "add", "-A")
    git(src / "environment" / "vendor", "commit", "-q", "-m", "vendored")
    (src / "environment" / "junk" / ".git").mkdir()
    (src / "environment" / "junk" / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    (src / "environment" / "only-git" / ".git").mkdir(parents=True)  # nothing else: skipped with it
    git(src, "init", "-q")  # the task dir itself is a checkout
    warnings: list[str] = []
    v = store.import_dir("t1", src, message="m", author=alice, warnings=warnings)
    names = sgit("ls-tree", "-r", "--name-only", v.id).splitlines()
    assert "environment/vendor/lib.py" in names and "environment/junk/a.txt" in names
    assert not any(".git/" in n or n.endswith("/.git") or n == ".git" for n in names)
    assert not any(n.startswith("environment/only-git") for n in names)
    (note,) = warnings
    for path in (".git", "environment/junk/.git", "environment/only-git/.git", "environment/vendor/.git"):
        assert path in note


def test_src_must_be_a_directory(store, tmp_path, alice):
    with pytest.raises(InvalidRequest):
        store.import_dir("t1", tmp_path / "missing", message="m", author=alice)


@pytest.mark.parametrize("name", ["foo.lock", "a..b", "-x", "x/y", "trailing.", "", "a b"])
def test_bad_task_names(store, make_task, alice, name):
    with pytest.raises(InvalidRequest):
        store.import_dir(name, make_task(), message="m", author=alice)


def test_bad_labels_are_rejected_before_writing(store, make_task, alice):
    with pytest.raises(InvalidRequest):
        store.import_dir("t1", make_task(), message="m", author=alice, labels={"x": "y" * 300})
    with pytest.raises(NotFound):
        store.get("t1")


def test_user_level_git_ignore_and_attributes_do_not_change_imports(
    store, make_task, tmp_path, monkeypatch, alice
):
    xdg = tmp_path / "xdg"
    (xdg / "git").mkdir(parents=True)
    (xdg / "git" / "ignore").write_text("*.md\ntests/\n")
    (xdg / "git" / "attributes").write_text("* text eol=crlf\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    v = store.import_dir("t1", make_task(), message="m", author=alice)
    assert v.subtrees[TaskSubtree.INSTRUCTION] is not None
    assert v.subtrees[TaskSubtree.TESTS] is not None


def test_history_limit_zero(store, make_task, alice):
    store.import_dir("t1", make_task(), message="m", author=alice)
    assert store.history("t1", limit=0) == []


def test_head_pushed_from_outside_nacra(store, make_task, sgit, alice, clock):
    """A head written by plain git (no Nacra metadata, no principal trailer) still reads fine."""
    v = store.import_dir("t1", make_task(), message="m", author=alice)
    inner = sgit("mktree", input=f"040000 tree {v.id}\tt2\n".encode())
    root = sgit("mktree", input=f"040000 tree {inner}\ttasks\n".encode())
    commit = sgit("commit-tree", root, "-m", "pushed by hand")
    sgit("update-ref", "refs/tasks/t2/head", commit)
    task = store.get("t2")
    assert task.head == v.id
    assert task.created_at.year == 2023  # the commit time of the hand-made commit
    version = store.version("t2")
    assert version.author is None
    assert store.set_labels("t2", {"origin": "push"}).labels["origin"] == "push"
    assert [t.name for t in store.list()] == ["t1", "t2"]


def test_ref_updates_are_compare_and_swap(store, make_task, alice):
    from nacra.core.errors import Conflict

    v = store.import_dir("t1", make_task(), message="m", author=alice)
    with pytest.raises(Conflict) as info:
        store._update_ref(store.head_ref("t1"), v.commit, "f" * 40)
    assert info.value.details["current"] == v.commit
    with pytest.raises(Conflict):
        store._update_ref(store.head_ref("t1"), v.commit, None)  # must not exist yet


def test_open_task_store_factory_for_control_wiring(config, make_task, alice):
    from nacra.tasks import open_task_store

    store = open_task_store(config)
    store.init()
    assert store.repo == config.tasks_repo
    assert (config.tasks_repo / "HEAD").is_file()
    v = store.import_dir("t1", make_task(), message="m", author=alice)
    ws = store.open_workspace("t1", holder=alice, lease_id="ls_x", root=config.workspaces_dir)
    assert ws.path.startswith(str(config.workspaces_dir)) and ws.base_version == v.id


def test_maintenance_packs_loose_objects(store, make_task, write, sgit, alice):
    src = make_task("t1")
    for n in range(30):
        write(src, {"tests/test.sh": f"#!/bin/sh\nexit {n % 2}\n# revision {n}\n"})
        store.import_dir("t1", src, message=f"v{n}", author=alice)
    loose = store.object_counts()
    assert loose["count"] > 50 and loose.get("packs", 0) == 0  # imports only ever write loose objects
    assert store.maintain() is False  # under git's default gc.auto threshold: nothing to do
    sgit("config", "gc.auto", "20")  # the threshold is git's own, set with git config
    assert store.maintain() is True
    packed = store.object_counts()
    assert packed["packs"] >= 1 and packed["count"] < loose["count"]
    assert len(store.history("t1", limit=100)) == 30  # every version is still readable
    assert store.version("t1").id == sgit("rev-parse", "refs/tasks/t1/head:tasks/t1")


def _many_loose(store, make_task, write, alice, n: int = 12) -> None:
    src = make_task("t1")
    for i in range(n):
        write(src, {"tests/test.sh": f"#!/bin/sh\nexit {i % 2}\n# revision {i}\n"})
        store.import_dir("t1", src, message=f"v{i}", author=alice)


def test_gc_runs_without_the_store_lock(store, make_task, write, sgit, alice):
    """A long gc never makes an import (which may hold the control plane's write transaction)
    wait: maintain() runs while another thread holds the store lock."""
    import threading

    _many_loose(store, make_task, write, alice)
    sgit("config", "gc.auto", "1")
    held, release = threading.Event(), threading.Event()

    def hold() -> None:
        with store._lock:
            held.set()
            release.wait(30)

    holder = threading.Thread(target=hold)
    holder.start()
    held.wait(5)
    done: list[bool] = []
    runner = threading.Thread(target=lambda: done.append(store.maintain()))
    runner.start()
    runner.join(20)
    finished_while_held = not runner.is_alive()
    release.set()
    holder.join(5)
    runner.join(30)
    assert finished_while_held and done == [True]
    assert store.object_counts()["packs"] >= 1


def test_gc_is_stopped_at_its_time_bound_and_the_store_keeps_working(store, make_task, write, sgit, alice):
    from nacra.tasks.git import GitCommandError

    _many_loose(store, make_task, write, alice)
    sgit("config", "gc.auto", "1")
    with pytest.raises(GitCommandError) as err:
        store.maintain(timeout_s=0.001)
    assert err.value.details["timed_out"] is True and err.value.details["group_gone"] is True
    assert not list(store.repo.glob("*.lock")) and not (store.repo / "gc.pid").exists()
    sgit("fsck", "--connectivity-only")
    src = make_task("t1")
    write(src, {"tests/test.sh": "#!/bin/sh\nexit 0\n# after\n"})
    store.import_dir("t1", src, message="after", author=alice)
    assert store.maintain() is True


def _dead_pid() -> int:
    proc = subprocess.Popen(["true"])
    proc.wait()
    return proc.pid


@pytest.mark.parametrize("left", ["gc.pid.lock", "gc.pid"])
def test_a_gc_stopped_before_it_armed_its_lock_cleanup_leaves_no_lock(
    store, make_task, write, sgit, alice, monkeypatch, left
):
    """X1: git creates gc.pid.lock (empty) and later renames it to gc.pid before it registers their
    cleanup; a gc stopped by its time bound in between left the file, and a leftover gc.pid.lock
    made every later gc fail. Deterministic: the stopped gc is simulated at that point."""
    from nacra.tasks.git import GitCommandError

    _many_loose(store, make_task, write, alice)
    sgit("config", "gc.auto", "1")
    pid = _dead_pid()
    real = store._git.run

    def stopped_gc(*args, **kwargs):
        if "gc" not in args:
            return real(*args, **kwargs)
        (store.repo / left).write_bytes(
            b"" if left == "gc.pid.lock" else f"{pid} {socket.gethostname()}".encode()
        )
        raise GitCommandError("git gc timed out", command=["gc"], timed_out=True, pid=pid, group_gone=True)

    monkeypatch.setattr(store._git, "run", stopped_gc)
    with pytest.raises(GitCommandError):
        store.maintain(timeout_s=1)
    assert not (store.repo / left).exists()
    monkeypatch.setattr(store._git, "run", real)
    assert store.maintain() is True


def test_a_stopped_gc_keeps_the_lock_files_of_another_gc(store, make_task, write, sgit, alice, monkeypatch):
    """Only the stopped gc's own files go: a gc.pid.lock or gc.pid naming another pid, an empty lock
    older than the stopped gc, and one still written to stay."""
    import time

    from nacra.tasks.store import clear_stopped_gc

    pid = _dead_pid()
    lock, pidfile = store.repo / "gc.pid.lock", store.repo / "gc.pid"
    lock.write_bytes(f"{os.getpid()} host".encode())
    pidfile.write_bytes(f"{os.getpid()} host".encode())
    assert clear_stopped_gc(store.repo, pid, time.time() - 5) == []
    lock.write_bytes(b"")
    os.utime(lock, (time.time() - 60, time.time() - 60))
    assert clear_stopped_gc(store.repo, pid, time.time()) == []
    lock.write_bytes(b"")
    real_sleep = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: (lock.write_bytes(b"123 host"), real_sleep(0)))
    assert clear_stopped_gc(store.repo, pid, time.time() - 5) == []
    assert lock.exists() and pidfile.exists()


def test_a_stopped_gc_keeps_a_gc_pid_of_its_pid_written_on_another_host(store) -> None:
    """Round 11 review: gc.pid was matched by pid only, so a live gc of another host sharing the
    repo (or one whose pid was reused) naming the same pid had its lock removed."""
    import time

    from nacra.tasks.store import clear_stopped_gc

    pid = _dead_pid()
    me = socket.gethostname()
    for name in ("gc.pid", "gc.pid.lock"):
        path = store.repo / name
        path.write_bytes(f"{pid} other-{me}".encode())
        assert clear_stopped_gc(store.repo, pid, time.time() - 5) == []
        assert path.exists()
        path.write_bytes(f"{pid} {me}".encode())
        assert clear_stopped_gc(store.repo, pid, time.time() - 5) == [name]
        assert not path.exists()


def test_one_maintenance_at_a_time_runs_a_gc(store, make_task, write, sgit, alice, monkeypatch) -> None:
    """Round 11 review: the cleanup after a stopped gc takes an empty gc.pid.lock created since
    it started for the stopped gc's; another maintenance's gc starting meanwhile could have
    created it. The gc lock is held across the gc and the cleanup, and a maintenance (in another
    process or this one) that finds it held skips its gc."""
    import fcntl
    import threading

    _many_loose(store, make_task, write, alice)
    sgit("config", "gc.auto", "1")
    real = store._git.run
    gcs: list[tuple[str, ...]] = []
    inside, release = threading.Event(), threading.Event()

    def counting(*args, **kwargs):
        if "gc" in args:
            gcs.append(args)
            inside.set()
            release.wait(10)
        return real(*args, **kwargs)

    monkeypatch.setattr(store._git, "run", counting)
    release.set()
    fd = os.open(store.repo, os.O_RDONLY)  # another process's maintenance holds the repo's flock
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert store.maintain() is False and not gcs
    finally:
        os.close(fd)
    release.clear()
    results: list[bool] = []
    first = threading.Thread(target=lambda: results.append(store.maintain()))
    first.start()
    assert inside.wait(10)
    assert store.maintain() is False and len(gcs) == 1  # this process: skipped while the first runs
    release.set()
    first.join(10)
    assert results == [True] and len(gcs) == 1


def test_gc_leaves_refs_and_reflogs_to_the_writers(store, make_task, write, sgit, alice):
    """No step of the gc locks the refs imports and commits update (packing refs, expiring reflogs)."""
    _many_loose(store, make_task, write, alice)
    sgit("config", "gc.auto", "1")
    assert store.maintain() is True
    assert (
        not (store.repo / "packed-refs").exists()
        or "refs/tasks/" not in (store.repo / "packed-refs").read_text()
    )
    assert (store.repo / "logs" / "refs" / "tasks" / "t1" / "head").is_file()


def test_snapshot_plus_advance_equals_import_dir(store, make_task, write, sgit, alice):
    src = make_task("t1")
    tree = store.snapshot(src)
    with pytest.raises(NotFound):  # a snapshot moves no ref
        store.get("t1")
    v1 = store.advance("t1", tree, message="m", author=alice)
    assert v1.id == tree and v1.commit == sgit("rev-parse", "refs/tasks/t1/head")
    other = store.import_dir("t2", make_task("t2"), message="m", author=alice)
    assert other.id == v1.id and other.subtrees == v1.subtrees
    # advance checks if_base under the store lock, like import_dir
    write(src, {"instruction.md": "More.\n"})
    tree2 = store.snapshot(src)
    with pytest.raises(Conflict):
        store.advance("t1", tree2, message="m", author=alice, if_base="0" * 40)
    assert store.version("t1").id == v1.id
    v2 = store.advance("t1", tree2, message="m", author=alice, if_base=v1.commit)
    assert v2.id == tree2 and store.history("t1")[0].id == tree2
    # the snapshot follows the import rules
    (src / "environment" / "empty").mkdir()
    with pytest.raises(InvalidRequest, match="empty directory"):
        store.snapshot(src)


def test_an_if_base_mismatch_names_the_head_commit_to_pass(store, make_task, alice) -> None:
    """R4-NC-8 / R4-T8 (C24): the conflict says which commit --if-base takes (the head commit, not
    the version id) instead of the generic 'read the current state'."""
    v1 = store.import_dir("t1", make_task("t1"), message="v1", author=alice)
    with pytest.raises(Conflict) as err:
        store.import_dir("t1", make_task("t1"), message="v2", author=alice, if_base="0" * 40)
    fix = err.value.details["fix"]
    assert f"--if-base {v1.commit}" in fix and "not the version id" in fix and "nacra task get t1" in fix
    with pytest.raises(Conflict) as err:
        store.import_dir("t2", make_task("t2"), message="v1", author=alice, if_base="0" * 40)
    assert "without --if-base" in err.value.details["fix"]


def test_heads_lists_every_head_commit(store, make_task, alice_agent):
    """R5 C10: the control plane compares heads() inside its write transaction to tell whether the
    tasks moved since it listed them; it must match what get() and list() report."""
    assert store.heads() == {}
    store.import_dir("t1", make_task("t1"), message="import", author=alice_agent)
    store.import_dir("t2", make_task("t2"), message="import", author=alice_agent)
    heads = store.heads()
    assert heads == {t.name: t.head_commit for t in store.list()}
    store.import_dir(
        "t1", make_task("t1", {"instruction.md": "changed\n"}), message="edit", author=alice_agent
    )
    assert store.heads()["t1"] != heads["t1"] and store.heads()["t2"] == heads["t2"]


def test_new_label_values_refuse_control_and_bidi_characters(store, make_task, alice):
    """R5 C04 owner default: a task.toml [metadata] label value, or a label set through Nacra, with
    an ESC sequence, a bidi control or a line feed is refused before anything is written."""
    toml = '[metadata]\nsuite = "toy\\u001b]0;TITLE\\u0007\\u001b[2K"\n'
    with pytest.raises(InvalidRequest, match=r"task.toml \[metadata\] label 'suite' holds a raw control"):
        store.import_dir("t1", make_task("t1", {"task.toml": toml}), message="m", author=alice)
    with pytest.raises(NotFound):
        store.get("t1")
    with pytest.raises(InvalidRequest, match="label 'owner' holds a raw control"):
        store.import_dir("t1", make_task(), message="m", author=alice, labels={"owner": "a\u202eb"})
    store.import_dir("t1", make_task(), message="m", author=alice, labels={"owner": "équipe"})
    # R5 review: format characters of ordinary text (a Persian ZWNJ, an emoji ZWJ sequence) are kept
    persian = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"
    toml = f'[metadata]\nsuite = "{persian}"\nteam = "\U0001f469\u200d\U0001f4bb"\n'
    store.import_dir("t2", make_task("t2", {"task.toml": toml}), message="m", author=alice)
    assert store.get("t2").labels["suite"] == persian
    with pytest.raises(InvalidRequest, match="label 'note'"):
        store.set_labels("t1", {"note": "one\ntwo"})


def test_a_timed_out_git_reports_whether_its_process_group_is_gone(tmp_path: Path, monkeypatch) -> None:
    """X1: a child of git that outlives SIGTERM is killed before the timeout is reported, so the
    caller's lock cleanup never races a live process of that gc (``group_gone``)."""
    from nacra.tasks import git as gitmod

    monkeypatch.setattr(gitmod, "_GROUP_GRACE_S", 0.3)
    fake = tmp_path / "fake-git"
    # the child ignores SIGTERM and does not hold git's output pipes: git exits, the child stays
    fake.write_text('#!/bin/sh\n(trap "" TERM; exec sleep 30 >/dev/null 2>&1 </dev/null) &\nexec sleep 30\n')
    fake.chmod(0o755)
    git = gitmod.Git(tmp_path / "r.git", executable=str(fake))
    with pytest.raises(gitmod.GitCommandError) as err:
        git.run("gc", timeout=0.5)
    assert err.value.details["timed_out"] is True and err.value.details["group_gone"] is True
    assert not gitmod._group_alive(err.value.details["pid"])
