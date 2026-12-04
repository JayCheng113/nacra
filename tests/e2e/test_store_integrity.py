"""Store integrity end to end on the real modules: a tampered index, a corrupt shared CAS blob,
`store verify`, `rollout read --all`, tier status, a catalog rebuild after losing every part, and
the README's backup and restore procedure."""

from __future__ import annotations

import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import pytest
from e2e_support import PYTHON, TASK, Running, ToyRepo
from test_campaign_flow import run_one_worker
from typer.testing import CliRunner

from nacra.cli.main import app
from nacra.control.daemon import Daemon
from nacra.core.bundle import EntryStorage, cas_key, index_key
from nacra.core.config import NacraConfig
from nacra.core.errors import Conflict
from nacra.core.ids import canonical_json, make_op_id
from nacra.core.models import CampaignSpec, Role, TrialState

BIG_AGENT = (
    "import json, os, pathlib\n"
    "out = pathlib.Path(os.environ['NACRA_OUTPUT_DIR'])\n"
    "(out / 'big.bin').write_bytes(bytes(range(256)) * 8192)  # 2 MiB, the same in every trial\n"
    "(out / 'small.txt').write_text('small ' + os.environ['NACRA_TRIAL_ID'])\n"
    "(out / 'result.json').write_text(json.dumps({'status': 'completed', 'reward': 1.0, 'passed': True}))\n"
)


def _spec(name: str, k: int) -> CampaignSpec:
    arm: dict[str, Any] = {
        "name": "model-a",
        "model": "model-a",
        "harness": {"kind": "command", "command": [PYTHON, "agent.py"]},
        "k": k,
        "timeout_s": 120,
    }
    return CampaignSpec.model_validate(
        {"version": 1, "name": name, "tasks": {"labels": {"suite": "toy"}}, "arms": [arm]}
    )


@pytest.fixture
def two_trials(nacrad: Running, toy_repo: ToyRepo, e2e_config: NacraConfig) -> list[Any]:
    owner = nacrad.client()
    token = owner.token_create(Role.WORKER, make_op_id("token.create", "worker")).result.token
    assert token is not None
    (toy_repo.task_dir / "agent.py").write_text(BIG_AGENT)
    owner.task_import(TASK, str(toy_repo.task_dir), make_op_id("task.import", TASK, "big"))
    owner.controller_acquire("integrity", make_op_id("controller.acquire", "integrity"))
    owner.campaign_apply(_spec("integrity", 2), make_op_id("campaign.apply", "integrity"), dry_run=False)
    assert run_one_worker(e2e_config, nacrad.url, token, max_trials=2) == 0
    trials = sorted(owner.trial_list(campaign="integrity"), key=lambda t: t.id)
    assert [t.state for t in trials] == [TrialState.COMMITTED] * 2
    return trials


def _cli(nacrad: Running, e2e_config: NacraConfig, *args: str) -> Any:
    env = {
        "NACRA_HOME": str(e2e_config.home),
        "NACRA_URL": nacrad.url,
        "NACRA_TOKEN": nacrad.owner_token,
    }
    return CliRunner().invoke(app, list(args), env=env)


def test_tampered_index_and_corrupt_cas_are_refused_and_reported(
    nacrad: Running, e2e_config: NacraConfig, two_trials: list[Any]
) -> None:
    owner = nacrad.client()
    first, second = two_trials
    store = e2e_config.home / "store"
    reader = nacrad.daemon.plane.components.bundles
    assert reader is not None

    # 1. an index.json edited after the commit no longer matches the committed index digest
    ikey = index_key(first.id, first.attempt)
    index = reader.index(first.id)
    trial_json = index.find("trial.json")
    forged = index.model_copy(
        update={
            "entries": [
                e.model_copy(update={"offset": trial_json.offset}) if e.path == "output/small.txt" else e
                for e in index.entries
            ]
        }
    )
    (store / ikey).write_bytes(canonical_json(forged))
    reader.invalidate()  # a cold reader (a restart) must not trust the edited file
    with pytest.raises(Conflict) as err:
        owner.rollout_read(first.id, "output/small.txt")
    assert err.value.details["reason"] == "index_mismatch"

    # 2. one flipped byte in the CAS blob both trials share
    big = reader.index(second.id).find("output/big.bin")
    assert big is not None and big.storage is EntryStorage.CAS
    blob = store / cas_key(big.digest)
    data = bytearray(blob.read_bytes())
    data[1000] ^= 0xFF
    blob.write_bytes(bytes(data))
    out = e2e_config.home / "big.out"
    result = _cli(
        nacrad, e2e_config, "rollout", "read", second.id, "output/big.bin", "--all", "--out", str(out)
    )
    assert result.exit_code == 1, result.output
    assert "does not match its digest" in result.output and not out.exists()

    # 3. store verify reports both trials, and brief shows them
    verify = _cli(nacrad, e2e_config, "store", "verify", "--campaign", "integrity")
    assert verify.exit_code == 1, verify.output
    assert first.id in verify.output and second.id in verify.output
    kinds = {a.kind for a in owner.brief(budget_tokens=20000).attention}
    assert "store" in kinds
    moved = list(
        (store / "quarantine" / cas_key(big.digest)).parent.glob(Path(cas_key(big.digest)).name + ".*")
    )
    assert len(moved) == 1  # moved aside under a name of its own, never deleted

    # tiers answer
    tiers = _cli(nacrad, e2e_config, "--json", "store", "tiers")
    assert tiers.exit_code == 0 and '"ok": true' in tiers.output


def test_catalog_rebuild_restores_every_row(
    nacrad: Running, e2e_config: NacraConfig, two_trials: list[Any]
) -> None:
    owner = nacrad.client()
    counts = (
        "select (select count(*) from trials), (select count(*) from files), (select count(*) from verdicts)"
    )
    before = owner.results_query(counts).rows
    assert before[0][0] == 2 and before[0][1] > 0
    parts = sorted((e2e_config.home / "catalog" / "trials").glob("part-*.parquet"))
    with open(parts[-1], "r+b") as f:  # truncate one part: queries on other tables keep working
        f.truncate(os.path.getsize(parts[-1]) // 2)
    assert owner.results_query("select count(*) from files").rows[0][0] == before[0][1]
    assert any(a.kind == "catalog" for a in owner.brief(budget_tokens=20000).attention)
    for part in Path(e2e_config.home / "catalog").rglob("part-*.parquet"):
        part.unlink()
    assert owner.results_query(counts).rows == [[0, 0, 0]]
    result = _cli(nacrad, e2e_config, "catalog", "rebuild")
    assert result.exit_code == 0, result.output
    assert "2 trial(s)" in result.output
    assert owner.results_query(counts).rows == before
    assert not any(a.kind == "catalog" for a in owner.brief(budget_tokens=20000).attention)


def _backup_while_running(home: Path, backup: Path) -> None:
    """README "Backup and restore", with nacrad running: the database through SQLite's online backup
    first, then the append-only task store and rollout store and the small files."""
    backup.mkdir()
    source, target = sqlite3.connect(home / "nacra.db"), sqlite3.connect(backup / "nacra.db")
    try:
        source.backup(target)
    finally:
        source.close()
        target.close()
    for name in ("tasks.git", "store", "policies", "campaigns", "ws"):
        shutil.copytree(home / name, backup / name, symlinks=True)
    shutil.rmtree(backup / "store" / ".nacra-tmp", ignore_errors=True)
    if (home / "config.yaml").exists():
        shutil.copy2(home / "config.yaml", backup / "config.yaml")
    subprocess.run(["git", "-C", str(backup / "tasks.git"), "fsck", "--connectivity-only"], check=True)


def test_the_documented_backup_procedure_restores_and_verifies(
    nacrad: Running, e2e_config: NacraConfig, two_trials: list[Any], tmp_path: Path
) -> None:
    """NEW-3: the README's backup procedure, taken while nacrad runs, restores a home whose event
    chain, store and rebuilt catalog verify; what happened after the backup is gone."""
    readme = (Path(__file__).resolve().parents[2] / "docs" / "OPERATOR_GUIDE.md").read_text()
    section = readme.split("## Backup and restore", 1)[1].split("\n## ", 1)[0]
    for step in (
        ".backup(",
        "tasks.git store policies campaigns ws",
        ".nacra-tmp",
        "fsck --connectivity-only",
    ):
        assert step in section, step
    assert "nacra events verify && nacra store verify --deep && nacra catalog rebuild" in section

    owner = nacrad.client()
    counts = "select (select count(*) from trials), (select count(*) from files)"
    before = owner.results_query(counts).rows
    home = e2e_config.home
    backup = tmp_path / "backup"
    _backup_while_running(home, backup)
    after = owner.journal_append("written after the backup", make_op_id("journal.note", "after")).result

    nacrad.daemon.shutdown()
    shutil.move(home, tmp_path / "home-before-restore")
    shutil.copytree(backup, home, symlinks=True)
    nacrad.daemon = Daemon(e2e_config, sweep_interval_s=0.2)  # the fixture stops this one
    nacrad.daemon.start_background()

    verified = _cli(nacrad, e2e_config, "events", "verify")
    assert verified.exit_code == 0, verified.output
    deep = _cli(nacrad, e2e_config, "--json", "store", "verify", "--deep")
    assert deep.exit_code == 0, deep.output
    rebuilt = _cli(nacrad, e2e_config, "catalog", "rebuild")
    assert rebuilt.exit_code == 0 and "2 trial(s)" in rebuilt.output, rebuilt.output
    restored = nacrad.client()  # the owner token from before the backup still works
    assert restored.results_query(counts).rows == before
    trials = sorted(restored.trial_list(campaign="integrity"), key=lambda t: t.id)
    assert [t.state for t in trials] == [TrialState.COMMITTED] * 2
    notes = restored.events_wait(0, kinds=["journal."], timeout_s=0, limit=100).events
    assert all(e.subject != after.id for e in notes)  # the note written after the backup is gone
