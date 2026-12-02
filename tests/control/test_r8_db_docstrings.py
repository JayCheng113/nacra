"""Round 8 review: ``COST_USD_MAX`` had been inserted between ``SPEND_BACKFILL_KEY`` and that
constant's attribute docstring, so documentation tools attached none to it and the text read as if
it described ``COST_USD_MAX``. Each module constant of ``control/db.py`` that has a docstring has
its own, right after it."""

from __future__ import annotations

import ast
import inspect
import itertools

from nacra.control import db


def _docstrings() -> dict[str, str]:
    body = ast.parse(inspect.getsource(db)).body
    found: dict[str, str] = {}
    for stmt, following in itertools.pairwise(body):
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(following, ast.Expr)
            and isinstance(following.value, ast.Constant)
            and isinstance(following.value.value, str)
        ):
            found[stmt.targets[0].id] = following.value.value
    return found


def test_the_spend_constants_each_carry_their_own_docstring() -> None:
    docs = _docstrings()
    assert docs["SPEND_BACKFILL_KEY"].startswith("``meta`` key set once ``token_spend``")
    assert docs["COST_USD_MAX"].startswith("The largest cost one attempt records")


def test_no_module_docstring_floats_without_a_constant_before_it() -> None:
    body = ast.parse(inspect.getsource(db)).body
    for before, stmt in itertools.pairwise(body):
        if (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            assert isinstance(before, ast.Assign | ast.AnnAssign), stmt.value.value[:60]
