"""Projections are a pure function of the event log: replaying it rebuilds them exactly."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from control_fakes import (
    ALICE,
    ALICE_AGENT,
    ALICE_AGENT_2,
    BOB,
    BOB_AGENT,
    CAROL,
    WORKER,
    Env,
    host_facts,
    spec,
)

from nacra.control.db import PROJECTION_TABLES
from nacra.core.bundle import ScrubFinding, ScrubReport
from nacra.core.errors import NotFound, Unavailable
from nacra.core.models import (
    Account,
    Classification,
    ClassKind,
    CredentialRef,
    CredentialSource,
    DiskKind,
    PolicyHook,
    ProviderKind,
    Role,
    TrialPhase,
    Verdict,
)
from nacra.store.catalog import ParquetCatalog


def _snapshot(env: Env) -> dict[str, list[tuple]]:
    out = {}
    for table in PROJECTION_TABLES:
        rows = env.plane.db.query(f"SELECT * FROM {table} ORDER BY 1")
        out[table] = [tuple(row) for row in rows]
    return out


def _scenario(env: Env) -> None:
    owner_token = env.plane.repo.tokens("alice")[0]
    alice = env.api(ALICE.model_copy(update={"token_id": owner_token.id}))
    sub = alice.token_create(Role.CONTROLLER, env.op(), agent="planner").result
    alice.token_revoke(sub.info.id, env.op())
    env.policy("confirm_completed", "confirm", "outcome.status == 'completed'")
    env.policy("fails", "qualify", "arm('model-a').genuine_fail >= 3")
    env.api(ALICE).policy_put(
        "fails", PolicyHook.QUALIFY, "arm('model-a').genuine_fail >= 2", env.op(), if_version=1
    )
    ref = CredentialRef(source=CredentialSource.ENV, locator="MY_KEY_VAR", inject_env="PROVIDER_KEY")
    env.api(ALICE).account_put(
        Account(name="mine", owner="alice", provider=ProviderKind.OPENROUTER, credential=ref), env.op()
    )
    env.api(ALICE_AGENT).decision_propose("A", env.op())
    env.api(ALICE_AGENT).decision_propose("B", env.op(), supersedes="D-1")
    env.api(CAROL).decision_ratify("D-1", env.op())
    env.api(CAROL).decision_ratify("D-2", env.op())
    env.api(BOB).decision_propose("C", env.op())
    env.api(ALICE).decision_ratify("D-3", env.op(), accept=False)
    env.api(ALICE_AGENT).journal_append("note", env.op())
    env.api(ALICE_AGENT).journal_append("checkpoint", env.op(), campaign="camp", kind="checkpoint")
    item = env.api(ALICE_AGENT).work_create("audit.trial", "audit", env.op()).result
    env.api(ALICE_AGENT_2).work_claim(env.op())
    env.clock.advance(env.plane.config.leases.work_ttl_s + 1)
    claim = env.api(BOB_AGENT).work_claim(env.op()).result
    lease = env.plane.leases.get(claim.lease_id)
    env.api(BOB_AGENT).work_complete(item.id, lease.id, lease.epoch, env.op(), result={"ok": 1})

    env.task("t1")
    env.task("t2")
    host = env.host(slots=2)
    env.api(WORKER).report_facts(host, host_facts("host-a", disk=DiskKind.HDD))
    env.policy("agents_need_owner", "approval", '"owner" if principal.is_agent else "controller"')
    campaign = spec(
        k=3,
        accounts=["mine"],
        stop_when="decided",
        policies={"confirm": ["confirm_completed"], "qualify": ["fails"], "approval": ["agents_need_owner"]},
    )
    plan = env.api(ALICE_AGENT).campaign_apply(campaign, env.op()).result  # owner-class for the agent
    env.api(ALICE).plan_approve(plan.id, env.op())
    # a new campaign's confirm binding is a human's to apply; the agent controls it from then on
    lease = env.api(ALICE).controller_acquire("camp", env.op()).result
    env.api(ALICE).campaign_apply(campaign, env.op(), dry_run=False, plan_id=plan.id)
    env.api(ALICE).controller_release("camp", lease.id, env.op())
    env.control()

    # Lease order is sample-major: t1#0, t2#0, t1#1, t2#1, ...
    a = env.lease(host)  # t1#0
    env.api(WORKER).heartbeat(a.trial.id, a.lease.id, a.lease.epoch, phase=TrialPhase.RUNNING)
    env.commit(a, passed=False, reward=0.0)
    b = env.lease(host)  # t2#0: quota -> requeued, account cools down
    quota = Classification(
        kind=ClassKind.INFRA,
        reason="quota",
        retryable=True,
        account_cooldown_until=env.clock.now() + timedelta(seconds=30),
    )
    env.commit(b, classification=quota)
    assert env.lease(host) is None
    env.clock.advance(31)
    c = env.lease(host)  # t2#0 attempt 2
    assert c.trial.id == b.trial.id and c.trial.attempt == 2
    env.clock.advance(80)  # lease lost -> requeued by the system
    d = env.lease(host)  # t2#0 attempt 3
    finding = ScrubFinding(path="output/x", rule="regex:token")
    env.api(WORKER).quarantine_trial(
        d.trial.id, d.lease.id, d.lease.epoch, ScrubReport(clean=False, findings=[finding]), env.op()
    )
    e = env.lease(host)  # t1#1: second fail decides t1 -> t1#2 cancelled
    assert e.trial.spec.task == "t1"
    env.commit(e, passed=False, reward=0.0)
    f = env.lease(host)  # t2#1
    assert f.trial.spec.task == "t2"
    env.commit(f, passed=True, reward=1.0)
    env.api(BOB_AGENT).verdict_propose(f.trial.id, Verdict.STALE, env.op(), reason="test")  # proposal only

    for task in ("t2", "t1"):  # t1's edit stales the evidence its stop_when decision rests on
        ws = env.api(ALICE).workspace_open(task, env.op()).result
        (env.plane.config.workspaces_dir / ws.id / "tests" / "test.sh").write_text("false\n")
        env.api(ALICE).workspace_commit(ws.id, "stricter tests", ws.base_commit, env.op())
        env.api(ALICE).workspace_close(ws.id, env.op())
    queued = [t.id for t in env.plane.repo.trials(campaign="camp", state="queued")]
    if queued:
        env.api(ALICE_AGENT).trial_cancel(queued, "enough", env.op())
    # a second campaign: one trial fails for good and is retried, the other is cancelled
    env.apply(spec("camp2", k=2))
    g = env.lease(host)
    assert g.trial.spec.campaign == "camp2"
    unsupported = Classification(kind=ClassKind.INFRA, reason="unsupported")
    env.api(WORKER).release_trial(g.trial.id, g.lease.id, g.lease.epoch, unsupported, env.op())
    env.api(ALICE_AGENT).trial_retry([g.trial.id], "fixed the worker", env.op())
    h = env.lease(host)
    env.api(WORKER).quarantine_trial(
        h.trial.id, h.lease.id, h.lease.epoch, ScrubReport(clean=False, findings=[finding]), env.op()
    )
    retried = env.api(ALICE_AGENT).trial_retry([h.trial.id], "fixed the leak", env.op(), quarantined=True)
    assert retried.result == [h.trial.id]
    others = [t.id for t in env.plane.repo.trials(campaign="camp2", state="queued") if t.id != g.trial.id]
    env.api(ALICE_AGENT).trial_cancel(others, "enough", env.op())
    env.api(ALICE).host_drain(host, env.op())
    env.api(ALICE).pause(env.op(), reason="x")
    env.api(ALICE).resume(env.op())


def test_rebuild_reproduces_every_projection(env: Env) -> None:
    _scenario(env)
    kinds = set(env.events())
    assert {
        "trial.committed",
        "trial.requeued",
        "trial.quarantined",
        "trial.cancelled",
        "campaign.decided",
        "verdict.stale",
    } - kinds <= {"verdict.stale"}  # staleness is recorded inside workspace.committed
    assert "workspace.committed" in kinds and "work.released" in kinds and "plan.approved" in kinds
    before = _snapshot(env)
    assert before["trials"] and before["decisions"] and before["work_items"]
    assert env.plane.repo.campaign("camp").decided == {}  # decided t1, reopened by its STALE evidence
    replayed = env.plane.projector.rebuild(env.plane.db)
    assert replayed == env.plane.events.head_seq()
    assert _snapshot(env) == before
    assert env.plane.events.verify_chain() == env.plane.events.head_seq()


# ================================================================ catalog rebuild and the store


def _catalog_with_bundles(env: Env, tmp_path: Path) -> tuple[ParquetCatalog, list[str]]:
    catalog = ParquetCatalog(tmp_path / "catalog")
    env.plane.components.catalog = catalog
    env.task("t1")
    host = env.host(slots=4)
    env.apply(spec(k=3))
    trials = [env.commit(env.lease(host)).id for _ in range(3)]
    return catalog, trials


def _counts(catalog: ParquetCatalog) -> list[list[int]]:
    sql = (
        "select (select count(*) from trials), (select count(*) from files), (select count(*) from verdicts)"
    )
    return catalog.query(sql).rows


def test_catalog_rebuild_keeps_the_catalog_when_the_store_is_unavailable(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    catalog, trials = _catalog_with_bundles(env, tmp_path)
    before = _counts(catalog)
    assert before[0][1] == 6  # two files per bundle
    original = env.bundles.index

    def index(trial: str, attempt: int | None = None):  # type: ignore[no-untyped-def]
        if trial == trials[1]:
            raise Unavailable("blobs", "blob store 'hot': get 'index.json' failed: timed out", store="hot")
        return original(trial, attempt)

    monkeypatch.setattr(env.bundles, "index", index)
    with pytest.raises(Unavailable) as err:
        env.api(ALICE).catalog_rebuild()
    assert err.value.details["store"] == "hot" and "nothing was swapped in" in err.value.message
    assert "nacra store tiers" in err.value.details["fix"]  # not "configure the blobs component" (C24)
    assert _counts(catalog) == before  # the old catalog, files rows included
    assert not env.plane.events.read(0, ["catalog.rebuilt"])
    assert not (catalog.root / ".rebuild").exists()

    # a bundle that is really gone is skipped: its trial goes in without files
    def gone(trial: str, attempt: int | None = None):  # type: ignore[no-untyped-def]
        if trial == trials[1]:
            raise NotFound("bundle", trial)
        return original(trial, attempt)

    monkeypatch.setattr(env.bundles, "index", gone)
    counts = env.api(ALICE).catalog_rebuild()
    assert counts.trials == 3 and counts.skipped_indexes == 1
    assert _counts(catalog)[0][:2] == [3, 4]


def test_rebuild_ignores_cached_indexes_of_lost_bundles(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A reader that caches indexes is asked for the store's (cached=False): a bundle lost since
    its index was read is skipped by a rebuild in a long-running nacrad as after a restart, so the
    files rows do not depend on uptime (round 4: R4-ST-5)."""
    catalog, trials = _catalog_with_bundles(env, tmp_path)
    original = env.bundles.index
    cache: dict[tuple[str, int | None], object] = {}

    def index(trial: str, attempt: int | None = None, *, cached: bool = True):  # type: ignore[no-untyped-def]
        if cached and (trial, attempt) in cache:
            return cache[(trial, attempt)]
        cache[(trial, attempt)] = found = original(trial, attempt)
        return found

    monkeypatch.setattr(env.bundles, "index", index)
    monkeypatch.setattr(env.bundles, "caches_indexes", True, raising=False)
    for trial in trials:  # read (and cached) while the bundles were there
        index(trial, 1)
    del env.bundles.members[trials[1]]  # the store lost it since
    counts = env.api(ALICE).catalog_rebuild()
    assert counts.skipped_indexes == 1
    assert _counts(catalog)[0][:2] == [3, 4]


def test_rebuild_keeps_committed_at_of_stale_trials(env: Env, tmp_path: Path) -> None:
    """A rebuild writes each trial's commit time (Trial.committed_at, from its trial.committed
    event), not its last update, so trials ratified or marked STALE later keep their commit time as
    live ingest does (round 4: R4-ST-4)."""
    catalog, trials = _catalog_with_bundles(env, tmp_path)
    commits = {e.subject: e.ts for e in env.plane.events.read(0, ["trial.committed"])}
    assert {t: env.plane.repo.require_trial(t).committed_at for t in trials} == commits
    env.clock.advance(600)
    env.api(ALICE).verdict_ratify(trials[0], Verdict.GENUINE_PASS, env.op())
    env.api(ALICE).verdict_ratify(trials[1], Verdict.GENUINE_PASS, env.op())
    env.clock.advance(600)
    env.api(ALICE_AGENT).verdict_propose(trials[1], Verdict.STALE, env.op(), reason="tests changed")
    env.api(ALICE).verdict_ratify(trials[1], Verdict.STALE, env.op())
    assert env.plane.repo.require_trial(trials[1]).verdict is Verdict.STALE
    later = env.plane.repo.require_trial(trials[0])
    assert later.updated_at > later.committed_at == commits[trials[0]]  # type: ignore[operator]
    sql = "select trial_id, committed_at from trials order by 1"
    live = catalog.query(sql).rows
    env.api(ALICE).catalog_rebuild()
    assert catalog.query(sql).rows == live
    assert env.plane.check_catalog() == 0
    for part in catalog.root.rglob("part-*.parquet"):  # the start-up backfill writes the same
        part.unlink()
    assert env.plane.check_catalog() == 3
    assert catalog.query(sql).rows == live


def test_startup_backfill_restores_verdict_records(env: Env, tmp_path: Path) -> None:
    catalog, trials = _catalog_with_bundles(env, tmp_path)
    env.api(ALICE).verdict_ratify(trials[0], Verdict.GENUINE_PASS, env.op())
    before = _counts(catalog)
    assert before[0][2] >= 4  # three commits and a ratification
    for part in catalog.root.rglob("part-*.parquet"):  # every part lost
        part.unlink()
    assert _counts(catalog) == [[0, 0, 0]]
    assert env.plane.check_catalog() == 3  # what a restart does
    assert _counts(catalog) == before
    # only the verdicts parts lost: the trials are there, their committed verdicts are not
    for part in (catalog.root / "verdicts").glob("part-*.parquet"):
        part.unlink()
    assert env.plane.check_catalog() == 3
    assert _counts(catalog) == before
    verdicts_parts = list((catalog.root / "verdicts").glob("part-*.parquet"))
    assert len(verdicts_parts) == 1  # the records went in as one part, not one part per record
    assert env.plane.check_catalog() == 0  # nothing lacks now: no scan, nothing queued


def test_verdict_backfill_covers_quarantined_trials(env: Env, tmp_path: Path) -> None:
    """Only the ``verdicts`` parts are lost: a restart restores the verdict records of quarantined
    and failed trials too (their INFRA proposals), not only those of committed trials, so the
    catalog matches a rebuild."""
    catalog, _ = _catalog_with_bundles(env, tmp_path)
    host = env.plane.repo.hosts()[0].id
    env.apply(spec("ended", k=2, max_attempts=1))
    quarantined = env.lease(host)
    finding = ScrubFinding(path="output/x", rule="regex:token")
    env.api(WORKER).quarantine_trial(
        quarantined.trial.id,
        quarantined.lease.id,
        quarantined.lease.epoch,
        ScrubReport(clean=False, findings=[finding]),
        env.op(),
    )
    failed = env.lease(host)
    gone = Classification(kind=ClassKind.INFRA, reason="image-not-found", retryable=False)
    env.api(WORKER).release_trial(failed.trial.id, failed.lease.id, failed.lease.epoch, gone, env.op())
    ended = {quarantined.trial.id, failed.trial.id}
    assert {t.state.value for t in map(env.plane.repo.require_trial, ended)} == {"quarantined", "failed"}
    sql = "select distinct trial_id from verdicts"
    before = sorted(r[0] for r in catalog.query(sql).rows)
    assert ended <= set(before)
    for part in (catalog.root / "verdicts").glob("part-*.parquet"):
        part.unlink()
    assert env.plane.check_catalog() == 5  # three committed trials, one quarantined, one failed
    assert sorted(r[0] for r in catalog.query(sql).rows) == before
    assert env.plane.check_catalog() == 0
