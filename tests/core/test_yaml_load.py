"""R5 C36 (RT5-8): YAML Nacra reads from people is loaded with its nesting bounded, so a few KB of
``[[[[...`` is a clean ``invalid`` instead of PyYAML's RecursionError."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from nacra.core.config import load_config
from nacra.core.errors import InvalidRequest
from nacra.core.yaml_load import YAML_MAX_DEPTH, YamlTooDeep, load_yaml


def _flow(depth: int) -> str:
    return "a: " + "[" * depth + "]" * depth + "\n"


def test_load_yaml_is_safe_load_up_to_the_bound() -> None:
    text = "name: x\nparams: {a: 1, b: [1, 2]}\nnested: " + "[" * 40 + "]" * 40 + "\n"
    assert load_yaml(text) == yaml.safe_load(text)
    with pytest.raises(yaml.constructor.ConstructorError):  # still the safe constructors only
        load_yaml("!!python/object/apply:os.system ['true']")


@pytest.mark.parametrize("depth", [YAML_MAX_DEPTH, 500, 3000])
def test_deeper_documents_are_refused_with_the_position(depth: int) -> None:
    with pytest.raises(YamlTooDeep) as err:
        load_yaml(_flow(depth))
    assert err.value.max_depth == YAML_MAX_DEPTH and isinstance(err.value, yaml.YAMLError)
    assert str(err.value).startswith(f"nests deeper than {YAML_MAX_DEPTH} levels at line 1, column ")
    block = "".join(f"{' ' * i}k{i}:\n" for i in range(100)) + " " * 100 + "v: 1\n"  # by indentation
    with pytest.raises(YamlTooDeep):
        load_yaml(block)


def test_a_deep_config_yaml_is_invalid(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(_flow(3000))
    with pytest.raises(InvalidRequest) as err:
        load_config(home, env={})
    assert f"nests deeper than {YAML_MAX_DEPTH} levels" in err.value.message
