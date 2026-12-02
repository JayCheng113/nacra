"""Round 10 (C26): a CLI user can follow the controller-lease and human-only fixes: `campaign
acquire` takes the lease, and plain `campaign get` shows the budget and params."""

from __future__ import annotations

from datetime import UTC

from nacra.core.ids import digest_json
from nacra.core.models import CampaignSpec, CampaignStatus


def _status(fx, **spec):  # type: ignore[no-untyped-def]
    return CampaignStatus(
        name="example",
        spec=CampaignSpec.model_validate(
            {
                "name": "example",
                "arms": [{"name": "a", "harness": {"kind": "command", "command": ["x"]}}],
                **spec,
            }
        ),
        spec_hash=digest_json("s"),
        created_by=fx.alice,
        created_at=fx.now,
        updated_at=fx.now,
    )


def test_campaign_get_shows_the_budget_and_params(cli, fx) -> None:  # type: ignore[no-untyped-def]
    status = _status(fx, budget={"max_usd": 0.3, "max_trials": 10}, params={"floor": 0.5, "note": "a\x1bb"})
    cli.api.responses.update(campaign_get=status)
    out = cli("campaign", "get", "example").stdout
    assert "budget: max_trials 10, max_usd 0.3" in out
    assert 'params: {"floor": 0.5, "note": "a\\u001bb"}' in out and "\x1b" not in out
    cli.api.responses.update(campaign_get=_status(fx))
    out = cli("campaign", "get", "example").stdout
    assert "budget: none" in out and "params:" not in out


def test_campaign_acquire_takes_the_controller_lease(cli, fx) -> None:  # type: ignore[no-untyped-def]
    lease = fx.lease()
    cli.api.responses.update(controller_acquire=fx.mutation(lease))
    result = cli("campaign", "acquire", "example")
    assert result.exit_code == 0, result.output
    assert cli.api.last("controller_acquire")["arg0"] == "example"
    assert "holding the controller lease of example until" in result.stdout
    assert "nacra campaign release example" in result.stdout
    # round 11, C26: the expiry in the one human format, to the second
    until = lease.expires_at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert f"lease of example until {until} (" in result.stdout and "+00:00" not in result.stdout


def test_campaign_acquire_twice_renews_instead_of_replaying(cli, fx) -> None:  # type: ignore[no-untyped-def]
    """Round 10 review: the op_id was derived from the campaign name alone, so a second run replayed
    the first grant (no renew, the first expiry printed) while the help promised a renewal. Each
    acquire records an event, so keying on the event seq gives each run its own key."""
    from nacra.core.api import Health

    cli.api.responses.update(controller_acquire=fx.mutation(fx.lease()))
    seqs = iter([11, 12])
    cli.api.responses["health"] = lambda: Health(version="0", seq=next(seqs), now=fx.now)
    for _ in range(2):
        assert cli("campaign", "acquire", "example").exit_code == 0
    keys = [kw["op_id"] for name, kw in cli.api.calls if name == "controller_acquire"]
    assert len(keys) == 2 and keys[0] != keys[1]
    # an explicit --op-id is used as given
    assert cli("campaign", "acquire", "example", "--op-id", "acquire:mine").exit_code == 0
    assert cli.api.last("controller_acquire")["op_id"] == "acquire:mine"


def test_store_verify_names_non_canonical_entries_as_unreferenced_entries(cli, fx) -> None:  # type: ignore[no-untyped-def]
    """Merge follow-up (round 11, C09): a deep verify also lists stray names and loose objects under
    bundles/<trial>/, so the CLI line no longer calls them all attempt directories."""
    from nacra.core.api import StoreVerifyReport

    names = ["bundles/tr_x/a01/", "bundles/tr_x/junk/", "bundles/tr_x/loose.bin"]
    report = StoreVerifyReport(checked=1, ok=1, deep=True, elapsed_ms=1.0, unreferenced=names)
    cli.api.responses.update(store_verify=report)
    result = cli("store", "verify", "--deep")
    assert result.exit_code == 0, result.output
    assert "3 unreferenced entr(ies) under bundles/<trial>/" in result.stdout
    assert "attempt director" not in result.stdout
    assert all(n in result.stdout for n in names)


def test_store_verify_prints_unreferenced_attempts_without_failing(cli, fx) -> None:  # type: ignore[no-untyped-def]
    """Round 10 (C30, interim): unreferenced attempt directories are listed, exit 0; the failed count
    counts trials (C19)."""
    from nacra.core.api import StoreVerifyReport

    report = StoreVerifyReport(checked=1, ok=1, deep=True, elapsed_ms=1.0, unreferenced=["bundles/tr_x/a1/"])
    cli.api.responses.update(store_verify=report)
    result = cli("store", "verify", "--deep")
    assert result.exit_code == 0, result.output
    assert "1 trial(s) checked (deep): 1 ok, 0 failed" in result.stdout
    assert "1 unreferenced entr(ies) under bundles/<trial>/" in result.stdout
    assert "bundles/tr_x/a1/" in result.stdout
