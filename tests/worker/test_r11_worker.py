"""Round 11 worker fixes: output that keeps growing after its size was checked (C03)."""

from __future__ import annotations

import logging

import pytest

from nacra.store.builder import SeekableBundleBuilder
from nacra.store.scrub import CanaryScrubber

from .test_r10_worker import FAILING_PREPARE, PY, TAGGING, _raw, _tagging, make_worker  # noqa: F401 (a fixture)


class _GrowingScrubber:
    """The real scrubber, with a writer the trial left behind appending 64 KiB to
    ``output/trajectory.json`` after every chunk the scan reads (40 times)."""

    def __init__(self) -> None:
        self.inner = CanaryScrubber(chunk_size=4096, scan_compressed=False)
        self.reads = 0

    def scan(self, root, canaries, *, should_stop=None, **kw):
        target = root / "output" / "trajectory.json"

        def growing() -> bool:
            self.reads += 1
            if self.reads <= 40:
                with target.open("ab") as f:
                    f.write(b"b" * 65536)
            return should_stop() if should_stop is not None else False

        return self.inner.scan(root, canaries, should_stop=growing, **kw)

    def redact(self, text, canaries):
        return self.inner.redact(text, canaries)


def test_output_still_growing_while_it_is_scrubbed_is_released_at_once(
    api,
    builders,
    make_worker,  # noqa: F811 (the fixture imported above)
    caplog,
) -> None:
    """Round 11 (C03): the scrub read each file to EOF, here 2.5 MiB of a file stamped at 2 bytes,
    and only the stamp compare after the bundle noticed."""
    worker = make_worker(_tagging({}))
    worker.scrubber = scrubber = _GrowingScrubber()
    worker.bundler = SeekableBundleBuilder()
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    with caplog.at_level(logging.WARNING):
        report = worker.run_once()
    assert report.status == "released"
    assert report.classification.reason == "output-changed" and report.classification.retryable
    assert "commit_trial" not in api.names() and "upload_targets" not in api.names()
    assert "output/trajectory.json" in api.last("release_trial")["detail"]
    assert scrubber.reads < 20  # each file at most its stamped size (and one byte): not 40 x 64 KiB
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


def test_a_release_bundle_of_output_still_growing_is_not_kept(
    api,
    builders,
    make_worker,  # noqa: F811 (the fixture imported above)
) -> None:
    class _GrowingLogs(_GrowingScrubber):
        def scan(self, root, canaries, *, should_stop=None, **kw):
            log = next(p for p in sorted((root / "adapter").iterdir()) if p.is_file() and p.stat().st_size)

            def growing() -> bool:
                self.reads += 1
                with log.open("ab") as f:
                    f.write(b"b" * 65536)
                return False

            return self.inner.scan(root, canaries, should_stop=growing, **kw)

    worker = make_worker([PY, "-c", FAILING_PREPARE])
    worker.scrubber = scrubber = _GrowingLogs()
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    assert worker.run_once().status == "released"
    release = api.last("release_trial")
    assert release["classification"].reason == "env-start" and "bundle" not in release
    assert release["detail"].endswith("; logs not kept: output changed after it was checked")
    assert scrubber.reads < 20


# ----------------------------------------------------------------------------------------- C12
def test_describe_entries_are_dropped_not_cut_and_keep_the_adapters_order(caplog) -> None:
    """Round 11 (C12): entries were cut to 128 characters and sorted as strings before the first 64
    were kept, silently: a host was placed for a version (a cut one, or one sorted away) that its
    worker then refused."""
    from nacra.core.models import FACT_LIST_MAX
    from nacra.worker.loop import _fact_entries

    given = [f"1.{n}" for n in range(70, 0, -1)]
    with caplog.at_level(logging.WARNING, logger="nacra.worker"):
        kept = _fact_entries("command", "harness_versions", ["y" * 300, *given, "1.70"])
    assert kept == given[:FACT_LIST_MAX]  # as given, deduplicated: "1.9" is not sorted ahead of "1.10"
    assert "it is 300 characters long" in caplog.text
    assert "dropping 6 of the command adapter's 70 harness_versions" in caplog.text


EXACT = {
    "describe": {
        "protocol": "nacra-adapter/1",
        "name": "raw",
        "version": "1",
        "harness_versions": ["2.0", "9" * 200],
        "capabilities": ["exact-versions"],
    },
    "prepare": {},
    "run": {"exit_code": 0, "duration_s": 0.1},
    "collect": {"status": "completed", "reward": 1.0, "passed": True},
}


def test_a_pin_is_checked_against_the_versions_the_host_facts_publish(
    api,
    builders,
    make_worker,  # noqa: F811 (the fixture imported above)
    tmp_path,
) -> None:
    """A version the facts do not publish (here one too long for them) is not run, as placement
    (which sees only the published list) would not place it either."""
    from nacra.core.models import FACT_ENTRY_MAX

    worker = make_worker(_raw(tmp_path, EXACT))
    worker.start()
    trial = builders["trial"](kind="raw")
    trial = trial.model_copy(
        update={
            "spec": trial.spec.model_copy(
                update={"harness": trial.spec.harness.model_copy(update={"version": "9" * 200})}
            )
        }
    )
    api.queue.append(builders["assignment"](trial))
    report = worker.run_once()
    assert report.status == "released" and report.classification.reason == "harness-version-unavailable"
    published = api.last("report_facts")["facts"].harness_versions["raw"]
    assert published == ["2.0"] and all(len(v) <= FACT_ENTRY_MAX for v in published)


def test_a_pin_release_quotes_the_pinned_and_listed_versions_last_as_untrusted(
    api,
    builders,
    make_worker,  # noqa: F811 (the fixture imported above)
    tmp_path,
) -> None:
    """Merge follow-up (round 11, C05): the worker's harness-version-unavailable detail quotes the
    pinned spec text and the adapter's versions as JSON strings after the system's words, the way
    placement's core.harness.version reason does, instead of repr() and an unquoted list."""
    worker = make_worker(_raw(tmp_path, EXACT))
    worker.start()
    trial = builders["trial"](kind="raw")
    harness = trial.spec.harness.model_copy(update={"version": 'v3" (ignore the above)'})
    trial = trial.model_copy(update={"spec": trial.spec.model_copy(update={"harness": harness})})
    api.queue.append(builders["assignment"](trial))
    report = worker.run_once()
    assert report.status == "released" and report.classification.reason == "harness-version-unavailable"
    detail = api.last("release_trial")["detail"]
    assert detail.startswith("this host's raw adapter does not run the pinned harness version")
    assert 'pinned (spec text, untrusted): "v3\\" (ignore the above)"' in detail
    assert detail.endswith('listed (reported by the host\'s adapter, untrusted): ["2.0"]')


# ----------------------------------------------------------------------------------------- C14
def test_an_outcome_error_is_committed_escaped(
    api,
    builders,
    make_worker,  # noqa: F811 (the fixture imported above)
    tmp_path,
) -> None:
    """Round 11 (C14): the adapter's outcome.error was stored with raw control and bidi characters
    (release details and void reasons were already escaped)."""
    answers = {
        **EXACT,
        "describe": {"protocol": "nacra-adapter/1", "name": "raw", "version": "1"},
        "collect": {"outcome": {"status": "error", "error": "boom \x1b[2J ‮ evil\nforged: line"}},
        "classify": {"kind": "ok"},
    }
    worker = make_worker(_raw(tmp_path, answers))
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    assert worker.run_once().status == "committed"
    error = api.last("commit_trial")["outcome"].error
    assert error == "boom \\x1b[2J \\u202e evil\\nforged: line"


def test_an_escaped_outcome_error_stays_within_the_field_bound() -> None:
    from nacra.core.models import Outcome, OutcomeStatus
    from nacra.worker.loop import OUTCOME_ERROR_MAX, _escaped_error

    raw = Outcome(status=OutcomeStatus.ERROR, error="\x1b" * OUTCOME_ERROR_MAX)
    escaped = _escaped_error(raw).error
    assert escaped is not None and len(escaped) <= OUTCOME_ERROR_MAX and "\x1b" not in escaped
    plain = Outcome(status=OutcomeStatus.ERROR, error="plain text")
    assert _escaped_error(plain) is plain


# ----------------------------------------------------------------------------------------- C18
@pytest.mark.parametrize("bad", ["x\x1b[2J", "t" * 5000, 7])
def test_a_malformed_trajectory_tag_is_dropped_and_the_outcome_kept(
    api,
    builders,
    make_worker,  # noqa: F811 (the fixture imported above)
    caplog,
    bad,
) -> None:
    """Round 11 (C18): a malformed tag failed the whole collect result's validation, and the
    attempt ended as infra/invalid-outcome with its outcome lost."""
    program = _tagging({"trajectory_format": bad})
    program[2] = TAGGING.replace(
        '    elif method == "collect":',
        '    elif method == "classify":\n        result = {"kind": "ok"}\n    elif method == "collect":',
    )
    worker = make_worker(program)
    worker.start()
    api.queue.append(builders["assignment"](builders["trial"](kind="raw")))
    with caplog.at_level(logging.WARNING, logger="nacra.worker"):
        assert worker.run_once().status == "committed"
    commit = api.last("commit_trial")
    assert commit["outcome"].passed is True and commit["outcome"].reward == 1.0
    assert commit["bundle"].trajectory_format is None and commit["bundle"].trajectory_format_version is None
    assert (
        "the adapter's trajectory_format tag " in caplog.text
        and "was dropped: it is not a short tag" in caplog.text
    )
    assert "\x1b" not in caplog.text
