from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

from nacra.adapters.transforms import TRANSFORMS, TransformError, apply_transforms

DIGEST = "example/toy@sha256:" + "0f" * 32


def _task(tmp_path: Path, toml: str) -> Path:
    d = tmp_path / "t"
    d.mkdir()
    (d / "task.toml").write_text(toml)
    return d


def _data(d: Path) -> dict:
    return tomllib.loads((d / "task.toml").read_text())


def test_strip_verifier_extras_handles_multiline_values_and_subtables(tmp_path):
    d = _task(
        tmp_path,
        'version = "1.0"\n'
        "[verifier]\n"
        "timeout_sec = 60.0   # keep\n"
        "separate = true\n"
        'extra_paths = [\n  "a",\n  "b",\n]\n'
        'note = """\nmulti\nline\n"""\n'
        "[verifier.env]\n"
        'FOO = "bar"\n'
        "[agent]\n"
        "timeout_sec = 10.0\n",
    )
    assert apply_transforms(["strip-verifier-extras"], d, {}) == ["strip-verifier-extras"]
    data = _data(d)
    assert data["verifier"] == {"timeout_sec": 60.0}
    assert data["agent"] == {"timeout_sec": 10.0} and data["version"] == "1.0"
    assert "# keep" in (d / "task.toml").read_text()


def test_strip_verifier_extras_keeps_requested_keys_and_is_a_noop_when_clean(tmp_path):
    d = _task(tmp_path, "[verifier]\ntimeout_sec = 1.0\nseparate = true\n")
    assert apply_transforms(["strip-verifier-extras"], d, {"verifier_keep": ["separate"]}) == []
    assert _data(d)["verifier"] == {"timeout_sec": 1.0, "separate": True}


def test_pin_image_digest(tmp_path):
    d = _task(tmp_path, '[environment]\ndocker_image = "example/toy:1"  # pinned below\ncpus = 1\n')
    assert apply_transforms(["pin-image-digest"], d, {"image_digests": {"example/toy:1": DIGEST}}) == [
        "pin-image-digest"
    ]
    assert _data(d)["environment"] == {"docker_image": DIGEST, "cpus": 1}
    # already pinned: nothing to do
    assert apply_transforms(["pin-image-digest"], d, {"image_digests": {}}) == []


@pytest.mark.parametrize(
    "options",
    [{}, {"image_digests": {"example/toy:1": "example/toy:latest"}}, {"image_digests": "nope"}],
)
def test_pin_image_digest_refuses_to_guess(tmp_path, options):
    d = _task(tmp_path, '[environment]\ndocker_image = "example/toy:1"\n')
    before = (d / "task.toml").read_text()
    with pytest.raises(TransformError):
        apply_transforms(["pin-image-digest"], d, options)
    assert (d / "task.toml").read_text() == before


def test_unknown_transform_and_missing_or_broken_toml(tmp_path):
    d = _task(tmp_path, "[verifier\n")
    with pytest.raises(TransformError, match="unknown"):
        apply_transforms(["make-it-pass"], d, {})
    with pytest.raises(TransformError, match="does not parse"):
        apply_transforms(["strip-verifier-extras"], d, {})
    (d / "task.toml").unlink()
    with pytest.raises(TransformError, match="not found"):
        apply_transforms(["pin-image-digest"], d, {})


def test_registry_is_documented():
    assert set(TRANSFORMS) == {"strip-verifier-extras", "pin-image-digest"}
    assert all(t.description for t in TRANSFORMS.values())
