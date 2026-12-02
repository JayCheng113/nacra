"""Dep keys per evidence kind and STALE determination when a new version changes a dependency."""

from __future__ import annotations

import pytest

from nacra.core.models import EvidenceKind, TaskSubtree, TrialState, Verdict
from nacra.tasks import affected_kinds, changed_subtrees, dep_keys, is_current, outdated_trials, stale_trials

AGENT, ORACLE, NOP = EvidenceKind.AGENT, EvidenceKind.ORACLE, EvidenceKind.NOP


@pytest.fixture
def versions(store, make_task, write, alice):
    """``edit(files) -> (before, after)``: import the base task, then the edited one."""
    src = make_task()
    base = store.import_dir("t1", src, message="base", author=alice)

    def edit(files):
        write(src, files)
        return base, store.import_dir("t1", src, message="edit", author=alice)

    return edit


@pytest.mark.parametrize(
    ("files", "changed", "stale_kinds"),
    [
        ({"solution/solve.sh": "echo other\n"}, {TaskSubtree.SOLUTION}, {ORACLE}),
        ({"tests/test.sh": "exit 1\n"}, {TaskSubtree.TESTS}, {AGENT, ORACLE, NOP}),
        ({"environment/Dockerfile": "FROM other\n"}, {TaskSubtree.ENVIRONMENT}, {AGENT, ORACLE, NOP}),
        ({"instruction.md": "Reworded.\n"}, {TaskSubtree.INSTRUCTION}, {AGENT}),
        ({"task.toml": "[metadata]\ndifficulty = 'hard'\n"}, {TaskSubtree.CONFIG}, {AGENT}),
        # top-level files outside the named subtrees form the "other" subtree: every kind depends on it
        ({"README.md": "notes\n"}, {TaskSubtree.OTHER}, {AGENT, ORACLE, NOP}),
        ({"agent.py": "print('v2')\n"}, {TaskSubtree.OTHER}, {AGENT, ORACLE, NOP}),
    ],
)
def test_dep_keys_follow_the_subtrees_each_kind_depends_on(store, versions, files, changed, stale_kinds):
    before, after = versions(files)
    assert after.id != before.id
    assert store.changed_subtrees(before, after) == changed
    assert changed_subtrees(before, after) == changed
    assert affected_kinds(changed) == stale_kinds
    old, new = dep_keys(before), dep_keys(after)
    assert {k for k in EvidenceKind if old[k] != new[k]} == stale_kinds


def test_removing_a_subtree_changes_dependent_keys(versions):
    before, after = versions({"solution/solve.sh": None})
    assert after.subtrees[TaskSubtree.SOLUTION] is None
    assert before.dep_key(ORACLE) != after.dep_key(ORACLE)
    assert before.dep_key(AGENT) == after.dep_key(AGENT)


def test_stale_trials_are_counted_evidence_with_an_old_dep_key(versions, trial, make_task, store, alice):
    before, after = versions({"tests/test.sh": "exit 1\n"})
    other = store.import_dir("t2", make_task("t2"), message="m", author=alice)
    trials = [
        trial(before, verdict=Verdict.GENUINE_PASS, index=0),
        trial(before, verdict=Verdict.GENUINE_FAIL, index=1),
        trial(before, verdict=Verdict.PENDING, index=2),  # not counted: cannot become STALE
        trial(before, verdict=Verdict.VOID, index=3),
        trial(after, verdict=Verdict.GENUINE_PASS, index=4),  # already current
        trial(other, verdict=Verdict.GENUINE_PASS, index=5),  # another task
    ]
    assert [t.spec.index for t in stale_trials(trials, after)] == [0, 1]
    assert is_current(trials[4], after) and not is_current(trials[0], after)
    assert not is_current(trials[5], after)


def test_solution_edit_keeps_agent_evidence_and_stales_oracle(versions, trial):
    before, after = versions({"solution/solve.sh": "echo better\n"})
    agent = trial(before, kind=AGENT, index=0)
    nop = trial(before, kind=NOP, index=1)
    oracle = trial(before, kind=ORACLE, index=2)
    assert stale_trials([agent, nop, oracle], after) == [oracle]


def test_outdated_trials_are_unfinished_work_on_an_old_dep_key(versions, trial):
    before, after = versions({"instruction.md": "New words.\n"})
    queued = trial(before, verdict=Verdict.PENDING, state=TrialState.QUEUED, index=0)
    running_oracle = trial(before, kind=ORACLE, verdict=Verdict.PENDING, state=TrialState.RUNNING, index=1)
    done = trial(before, state=TrialState.COMMITTED, index=2)
    assert outdated_trials([queued, running_oracle, done], after) == [queued]


def test_other_subtree_is_the_tree_of_the_unnamed_top_level_entries(store, make_task, write, sgit, alice):
    src = make_task("t1")
    plain = store.import_dir("t1", src, message="m", author=alice)
    assert plain.subtrees[TaskSubtree.OTHER] is None  # only named subtrees at the top level

    write(src, {"agent.py": "print('hi')\n", "lib/util.py": "X = 1\n"})
    v = store.import_dir("t1", src, message="m", author=alice)
    listing = sgit("ls-tree", v.id).splitlines()
    named = {"instruction.md", "task.toml", "environment", "tests", "solution"}
    rest = "".join(line + "\n" for line in listing if line.split("\t", 1)[1] not in named)
    assert v.subtrees[TaskSubtree.OTHER] == sgit("mktree", input=rest.encode())

    # editing a nested file of an unnamed directory changes "other" too
    write(src, {"lib/util.py": "X = 2\n"})
    after = store.import_dir("t1", src, message="m", author=alice)
    assert store.changed_subtrees(v, after) == {TaskSubtree.OTHER}


def test_top_level_program_edit_stales_agent_evidence_but_solution_edit_does_not(versions, trial):
    _, v1 = versions({"agent.py": "print('v1')\n"})
    _, v2 = versions({"agent.py": "print('v2')\n"})  # the program a command harness runs
    on_v1 = [trial(v1, kind=AGENT, index=0), trial(v1, kind=ORACLE, index=1)]
    assert stale_trials(on_v1, v2) == on_v1
    _, v3 = versions({"solution/solve.sh": "echo better\n"})
    agent, oracle = trial(v2, kind=AGENT, index=2), trial(v2, kind=ORACLE, index=3)
    assert stale_trials([agent, oracle], v3) == [oracle]
