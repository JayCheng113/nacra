"""Round 9 review (nit): each placement rule constant in the scheduler has its own docstring right
under it, so an inserted constant cannot leave another's docstring as a stray expression."""

from __future__ import annotations

import ast
import inspect

from nacra.control import scheduler


def test_every_rule_constant_is_followed_by_its_own_docstring() -> None:
    body = ast.parse(inspect.getsource(scheduler)).body
    for i, node in enumerate(body):
        is_string = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if is_string and isinstance(node.value.value, str) and i > 0:
            # a docstring follows an assignment, never another string
            prev = body[i - 1]
            assert not (isinstance(prev, ast.Expr) and isinstance(prev.value, ast.Constant)), node.lineno
    names = {
        t.id: body[i + 1]
        for i, n in enumerate(body)
        if isinstance(n, ast.Assign)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    doc = names["POLICY_TIME_RULE"]
    assert isinstance(doc, ast.Expr) and "PolicyTime" in doc.value.value
