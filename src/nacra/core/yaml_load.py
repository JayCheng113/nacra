"""Bounded YAML loading for the YAML Nacra reads from people: campaign specs and ``config.yaml``.

PyYAML's composer and constructor recurse once per nesting level, so a few kilobytes of ``[[[[...``
raise ``RecursionError`` (an ``internal`` error over MCP, a traceback in the CLI). :func:`load_yaml`
is ``yaml.safe_load`` with the nesting bounded while the document is composed, before the recursion
gets deep: past :data:`YAML_MAX_DEPTH` levels it raises :class:`YamlTooDeep`, a ``yaml.YAMLError``
with the position, which callers report like any other YAML error.
"""

from __future__ import annotations

from typing import Any

import yaml

__all__ = ["YAML_MAX_DEPTH", "YamlTooDeep", "load_yaml"]

YAML_MAX_DEPTH = 64
"""Most nested levels (collections and the scalars in them) a loaded document may have. A resource
bound, not a rule: campaign specs and config files nest a few levels (``params`` hold scalars)."""


class YamlTooDeep(yaml.YAMLError):
    """The document nests deeper than the loader's bound (``problem_mark``: where it went past)."""

    def __init__(self, max_depth: int, mark: Any = None) -> None:
        self.max_depth = max_depth
        self.problem_mark = mark
        where = f" at line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        super().__init__(f"nests deeper than {max_depth} levels{where}")


class _BoundedLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` (the same constructors) whose composer counts how deep it is."""

    def __init__(self, stream: str, max_depth: int) -> None:
        super().__init__(stream)
        self._max_depth = max_depth
        self._depth = 0

    def compose_node(self, parent: Any, index: Any) -> Any:
        self._depth += 1
        try:
            if self._depth > self._max_depth:
                raise YamlTooDeep(self._max_depth, self.peek_event().start_mark)
            return super().compose_node(parent, index)
        finally:
            self._depth -= 1


def load_yaml(text: str, *, max_depth: int = YAML_MAX_DEPTH) -> Any:
    """``yaml.safe_load(text)`` that raises :class:`YamlTooDeep` for a document nested deeper than
    ``max_depth`` levels, and for any other input PyYAML cannot read without exhausting the stack."""
    loader = _BoundedLoader(text, max_depth)
    try:
        return loader.get_single_data()
    except RecursionError:
        raise YamlTooDeep(max_depth) from None
    finally:
        loader.dispose()
