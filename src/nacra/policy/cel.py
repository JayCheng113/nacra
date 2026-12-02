"""CEL runtime for Nacra policies, built on cel-python (``import celpy``).

Everything that touches cel-python directly lives here, so the rest of the policy module works with
plain Python values:

* :func:`parse` turns CEL source into an AST (cached by source text, thread-safe).
* :func:`to_cel` converts Python values, enums, datetimes and pydantic models into CEL values. Map
  entries whose value is ``None`` are dropped: a fact that is not known is *absent* (test it with
  ``has(host.facts.work_disk.fsync_p99_ms)``), never ``null``.
* :func:`check_limits` refuses an AST over the node budget or with comprehension macros nested
  deeper than the limit (:class:`CelLimits`, from ``limits.policy_*``).
* :func:`run` evaluates an AST (or any sub-tree of one) against variables and extension functions,
  under a step budget and a deadline (:class:`CelLimits`); past either it raises
  :class:`BudgetExceeded`, which every hook treats as a failed evaluation (fail closed). Operators
  whose work grows with their operands (``+``, ``==`` of lists, ``in``, ``string()``) take steps
  for the size they copy or walk, so the budget bounds memory as well as time.
* :func:`arm_function` builds the ``arm(name)`` extension function over per-arm statistics.
* :func:`describe_error` turns cel-python errors into short messages that never contain the
  evaluation context.

Numbers compare across ``int``, ``uint`` and ``double`` (``1 == 1.0``, ``2 < 2.5``), as the current
CEL specification defines. cel-python 0.5 would otherwise report "no matching overload", so a policy
such as ``arm("model-a").genuine_pass_rate <= params.x`` would fail just because a campaign wrote
``x: 1`` instead of ``x: 1.0``. Arithmetic stays strictly typed (use ``double(n)``).
"""

from __future__ import annotations

import logging
import operator
import re
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import Enum
from typing import Any

import celpy
import lark
from celpy import celtypes
from celpy.evaluation import (
    Activation,
    CELEvalError,
    Evaluator,
    NameContainer,
    base_functions,
    bool_eq,
    bool_ge,
    bool_gt,
    bool_le,
    bool_lt,
    bool_ne,
)
from pydantic import BaseModel

from nacra.core.config import LimitConfig
from nacra.core.errors import InvalidRequest

__all__ = [
    "COMPARISONS",
    "DEFAULT_LIMITS",
    "MACROS",
    "BudgetExceeded",
    "CELEvalError",
    "CelBudget",
    "CelFunction",
    "CelLimits",
    "arm_function",
    "check_limits",
    "describe_error",
    "from_cel",
    "parse",
    "run",
    "to_cel",
]

CelFunction = Callable[..., Any]
"""A CEL extension function: takes and returns CEL values (or a ``CELEvalError``)."""

_ENV = celpy.Environment()
# cel-python logs each operation with its operands written out at DEBUG; a policy's values can be far
# larger written out than the steps they took to build, so nacrad's DEBUG level never reaches it.
logging.getLogger("celpy").setLevel(logging.INFO)
_PARSE_LOCK = threading.Lock()
_AST_CACHE: dict[str, lark.Tree] = {}
_AST_CACHE_MAX = 4096
_ERROR_MAX = 300

_NUMBERS = (celtypes.IntType, celtypes.UintType, celtypes.DoubleType)


# ============================================================================== numeric comparison


def _py_number(value: Any) -> int | float:
    return float(value) if isinstance(value, celtypes.DoubleType) else int(value)


def _comparison(base: CelFunction, op: Callable[[Any, Any], bool]) -> CelFunction:
    """Wrap a cel-python comparison so ``int``/``uint``/``double`` operands compare by value.

    Python compares ``int`` with ``float`` exactly, so no precision is lost for large integers.
    Everything else (errors, same-type operands, other types) goes to cel-python unchanged.
    """

    def compare(a: Any, b: Any) -> Any:
        if isinstance(a, _NUMBERS) and isinstance(b, _NUMBERS) and type(a) is not type(b):
            return celtypes.BoolType(op(_py_number(a), _py_number(b)))
        return base(a, b)

    compare.__name__ = base.__name__
    compare.__doc__ = f"{base.__name__} with cross-type numeric comparison."
    return compare


COMPARISONS: dict[str, CelFunction] = {
    "_<_": _comparison(bool_lt, operator.lt),
    "_<=_": _comparison(bool_le, operator.le),
    "_>_": _comparison(bool_gt, operator.gt),
    "_>=_": _comparison(bool_ge, operator.ge),
    "_==_": _comparison(bool_eq, operator.eq),
    "_!=_": _comparison(bool_ne, operator.ne),
}
"""Comparison operators installed into every evaluation (see the module docstring)."""


# ========================================================================================= limits

_LIMIT_DEFAULTS = LimitConfig()


@dataclass(frozen=True, slots=True)
class CelLimits:
    """Resource bounds of CEL policies and expressions (``limits.policy_*`` in ``config.yaml``). They
    bound the work one evaluation can cost the control plane; they are not policy rules.

    * ``max_nodes``: syntax-tree nodes an expression may have (checked when it is compiled: at
      ``policy_put``, when policy files load and when a campaign is applied).
    * ``max_macro_depth``: how deep comprehension macros (``map``, ``filter``, ``all``, ``exists``,
      ``exists_one``) may nest inside each other's bodies (also at compile); their cost is the
      product of the list lengths.
    * ``max_steps``: evaluator steps (syntax-tree visits, macro bodies included) one evaluation may
      take; past it the evaluation fails.
    * ``timeout_s``: wall-clock time one evaluation may take (a ``stop_when: decided`` analysis
      shares one deadline); past it the evaluation fails.
    """

    max_nodes: int = _LIMIT_DEFAULTS.policy_max_nodes
    max_macro_depth: int = _LIMIT_DEFAULTS.policy_macro_depth
    max_steps: int = _LIMIT_DEFAULTS.policy_eval_steps
    timeout_s: float = _LIMIT_DEFAULTS.policy_eval_timeout_s


DEFAULT_LIMITS = CelLimits()
"""The defaults of ``LimitConfig.policy_*`` (one place to change them), used where no configured
limits are passed."""

MACROS = frozenset({"map", "filter", "all", "exists", "exists_one", "reduce"})
"""Comprehension macros: their body runs once per element of the list or map they are called on."""


class BudgetExceeded(Exception):
    """A CEL evaluation went past its step budget or deadline (:class:`CelLimits`)."""


class CelBudget:
    """Steps and time left for one evaluation. ``deadline`` (a ``time.monotonic()`` value) defaults
    to ``limits.timeout_s`` from now; several evaluations can share one (a ``decided`` analysis, the
    policies of one :meth:`~nacra.policy.engine.CelPolicyEngine.check`). Every charge checks the
    deadline, so an evaluation stops at the first step past it."""

    __slots__ = ("deadline", "limits", "steps_left")

    def __init__(self, limits: CelLimits = DEFAULT_LIMITS, *, deadline: float | None = None) -> None:
        self.limits = limits
        self.steps_left = limits.max_steps
        self.deadline = time.monotonic() + limits.timeout_s if deadline is None else deadline

    def step(self) -> None:
        self.charge(1)

    def charge(self, steps: int) -> None:
        """Take ``steps`` (a syntax-tree visit is one; see :data:`SIZE_ITEMS_PER_STEP`)."""
        self.steps_left -= steps
        if self.steps_left < 0:
            raise BudgetExceeded(
                f"evaluation exceeded its budget of {self.limits.max_steps} steps "
                "(limits.policy_eval_steps): nest fewer map/filter/all/exists over long lists, and "
                "build, compare or convert shorter lists and strings"
            )
        if time.monotonic() > self.deadline:
            raise BudgetExceeded(
                f"evaluation took longer than {self.limits.timeout_s:g} s (limits.policy_eval_timeout_s)"
            )


SIZE_ITEMS_PER_STEP = 8
"""List items and map entries one step pays for in an operation that builds or walks a value."""
SIZE_CHARS_PER_STEP = 64
"""Characters (of strings) or bytes one step pays for in such an operation."""


def _charge_size(budget: CelBudget, values: Sequence[Any], *, deep: bool) -> None:
    """Charge ``budget`` for the size of ``values``: one step per :data:`SIZE_ITEMS_PER_STEP` list
    items and map entries and per :data:`SIZE_CHARS_PER_STEP` characters or bytes, of the values
    themselves (``deep=False``: what a concatenation copies) or of everything inside them (``True``:
    what a comparison, a membership test or ``string()`` walks). The walk stops as soon as the steps
    left are spent, so a value that holds one list many times over (cheap to build: each copy is a
    reference) costs at most the budget to measure, never its full expanded size."""
    room = budget.steps_left
    items = chars = 0
    stack = list(values)
    while stack:
        value = stack.pop()
        if isinstance(value, str | bytes):
            chars += len(value)
        elif isinstance(value, Mapping | list | tuple):
            items += len(value)
        else:
            continue
        if items // SIZE_ITEMS_PER_STEP + chars // SIZE_CHARS_PER_STEP > room:
            break  # spent: charging raises
        if deep and isinstance(value, Mapping):
            stack.extend(value.keys())
            stack.extend(value.values())
        elif deep and isinstance(value, list | tuple):
            stack.extend(value)
    budget.charge(items // SIZE_ITEMS_PER_STEP + chars // SIZE_CHARS_PER_STEP)


_CONTAINERS = (Mapping, list, tuple)


def _sized_functions(budget: CelBudget, base: Mapping[str, CelFunction]) -> dict[str, CelFunction]:
    """The operators and functions whose work grows with the size of their operands, charging
    ``budget`` for it before they run (see :func:`_charge_size`): ``+`` copies both operands,
    ``==``/``!=`` of two lists or maps and ``in``/``contains`` on a list walk them, ``in`` and
    ``contains`` on a string scan it, and ``string()`` of a list, map or bytes writes it out.
    Without this one step could double a string (``.map(x, x + x)``) or compare a list that holds
    another one thousands of times over."""

    def add(a: Any, b: Any) -> Any:
        if isinstance(a, str | bytes | list) and isinstance(b, str | bytes | list):
            _charge_size(budget, (a, b), deep=False)
        return base["_+_"](a, b)

    def compare(name: str) -> CelFunction:
        def sized(a: Any, b: Any) -> Any:
            if isinstance(a, _CONTAINERS) and isinstance(b, _CONTAINERS):
                _charge_size(budget, (a, b), deep=True)
            return base[name](a, b)

        sized.__name__ = name
        return sized

    def scanned(container: Any, item: Any) -> None:
        if isinstance(container, list | tuple):  # compares the item with every element
            _charge_size(budget, (container, item), deep=True)
        elif isinstance(container, str | bytes):  # a substring search
            _charge_size(budget, (container, item), deep=False)

    def member_in(item: Any, container: Any) -> Any:
        scanned(container, item)
        return base["_in_"](item, container)

    def contains(container: Any, *args: Any) -> Any:
        if len(args) == 1:
            scanned(container, args[0])
        return base["contains"](container, *args)

    def string(*args: Any) -> Any:
        if len(args) == 1 and isinstance(args[0], (*_CONTAINERS, bytes)):
            _charge_size(budget, args, deep=True)
        return base["string"](*args)

    return {
        "_+_": add,
        "_==_": compare("_==_"),
        "_!=_": compare("_!=_"),
        "_in_": member_in,
        "contains": contains,
        "string": string,
    }


class _QuietActivation(Activation):
    """cel-python's activation, without its variables in ``repr``: cel-python writes the whole
    activation into the message of an undeclared name, and a variable can hold a value whose text
    is far larger than the steps it took to build (a list holding another one many times over).
    :func:`describe_error` cuts that part off anyway."""

    def __repr__(self) -> str:
        return "Activation(...)"

    def clone(self) -> Activation:
        clone = _QuietActivation()
        clone.identifiers = self.identifiers.clone()
        clone.functions = self.functions.copy()
        clone.package = self.package
        return clone

    def nested_activation(self, annotations: Any = None, vars: Any = None) -> Activation:
        return _QuietActivation(
            annotations=annotations, vars=vars, functions=self.functions, package=self.package, based_on=self
        )


class _BudgetedEvaluator(Evaluator):
    """cel-python's evaluator charging one step per syntax-tree visit, macro bodies included."""

    def __init__(self, ast: lark.Tree, activation: Any, budget: CelBudget) -> None:
        super().__init__(ast, activation)
        self.budget = budget

    def sub_evaluator(self, ast: lark.Tree) -> Evaluator:
        return _BudgetedEvaluator(ast, self.activation, self.budget)

    def _visit_tree(self, tree: lark.Tree) -> Any:
        self.budget.step()
        return super()._visit_tree(tree)

    def member_dot(self, tree: lark.Tree) -> Any:
        """``e.f``: cel-python's field selection, except that selecting a field of a value that has
        none (a list, a number) names the value's type, not its whole text (see
        :class:`_QuietActivation`)."""
        member_tree, name_token = tree.children
        member = self.visit(member_tree)
        name = str(name_token)
        if isinstance(member, CELEvalError):
            return member
        if isinstance(member, NameContainer):
            if name in member:
                return member[name].value
            return CELEvalError(f"No {name!r} in bindings {sorted(member.keys())}", KeyError, None, tree=tree)
        if isinstance(member, celtypes.MessageType):
            return member.get(name)
        if isinstance(member, celtypes.MapType):
            try:
                return member[name]
            except KeyError:
                return CELEvalError(f"no such member in mapping: {name!r}", KeyError, None, tree=tree)
        message = f"a {cel_type_name(member)} does not support field selection ({name!r})"
        return CELEvalError(message, TypeError, None, tree=tree)


class _BudgetedRunner(celpy.InterpretedRunner):
    def __init__(self, ast: lark.Tree, functions: Mapping[str, CelFunction], budget: CelBudget) -> None:
        merged = {**base_functions, **functions}
        super().__init__(_ENV, ast, functions={**merged, **_sized_functions(budget, merged)})
        self.budget = budget

    def new_activation(self) -> Activation:
        env = self.environment
        return _QuietActivation(package=env.package, annotations=env.annotations, functions=self.functions)

    def evaluate(self, context: Any) -> Any:
        evaluator = _BudgetedEvaluator(self.ast, self.new_activation(), self.budget)
        return evaluator.evaluate(context)


def _macro_name(node: lark.Tree) -> str | None:
    if node.data != "member_dot_arg" or len(node.children) < 2:
        return None
    token = node.children[1]
    return str(token) if isinstance(token, lark.Token) and str(token) in MACROS else None


def check_limits(ast: lark.Tree, limits: CelLimits = DEFAULT_LIMITS) -> None:
    """Refuse an expression whose syntax tree is larger than ``limits.max_nodes`` or nests macro
    bodies deeper than ``limits.max_macro_depth`` (``InvalidRequest`` with ``limit``, ``fix``)."""
    nodes = 0
    deepest = 0
    stack: list[tuple[lark.Tree, int]] = [(ast, 0)]
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if nodes > limits.max_nodes:
            raise InvalidRequest(
                f"CEL expression has more than {limits.max_nodes} syntax nodes (limits.policy_max_nodes)",
                limit="limits.policy_max_nodes",
                max=limits.max_nodes,
                fix="shorten the expression (long literal lists can live in campaign params or labels); "
                "an owner can raise limits.policy_max_nodes in config.yaml",
            )
        macro = _macro_name(node)
        if macro is not None:
            deepest = max(deepest, depth + 1)
        for i, child in enumerate(node.children):
            if isinstance(child, lark.Tree):
                inside = macro is not None and i >= 2  # the macro's arguments: its body runs per item
                stack.append((child, depth + 1 if inside else depth))
    if deepest > limits.max_macro_depth:
        raise InvalidRequest(
            f"CEL expression nests comprehension macros (map, filter, all, exists, exists_one) "
            f"{deepest} deep, more than {limits.max_macro_depth} (limits.policy_macro_depth): each "
            "level multiplies the work by the length of its list",
            limit="limits.policy_macro_depth",
            max=limits.max_macro_depth,
            depth=deepest,
            fix="nest fewer macros (compute an inner result once, or test membership with 'in'); an "
            "owner can raise limits.policy_macro_depth in config.yaml",
        )


# ======================================================================================== parsing

PARSE_FIX = (
    "correct the CEL at that line and column and send it again (line 1 is the first line of the "
    "expression; in a policy file, the first line after its // header lines); docs/INTERFACES.md "
    "section 6 lists the variables each hook sees"
)
"""The ``fix`` of a CEL parse error (a policy file's errors give the line in the file too)."""


def parse(source: str) -> lark.Tree:
    """Parse CEL ``source`` into an AST. Raises ``InvalidRequest`` with line and column on errors.

    ASTs are cached by source text and never mutated by evaluation, so one AST may be evaluated
    from several threads at once.
    """
    with _PARSE_LOCK:
        cached = _AST_CACHE.get(source)
        if cached is not None:
            return cached
        try:
            ast = _ENV.compile(source)
        except celpy.CELParseError as exc:
            line = getattr(exc, "line", None)
            column = getattr(exc, "column", None)
            snippet = str(exc.args[0]).rstrip() if exc.args else ""
            where = f" at line {line}, column {column}" if line is not None else ""
            raise InvalidRequest(
                f"CEL parse error{where}:\n{snippet}" if snippet else f"CEL parse error{where}",
                line=line,
                column=column,
                fix=PARSE_FIX,
            ) from None
        except Exception as exc:  # lark can raise other errors on malformed input
            raise InvalidRequest(f"CEL parse error: {exc}", fix=PARSE_FIX) from None
        if len(_AST_CACHE) >= _AST_CACHE_MAX:
            _AST_CACHE.pop(next(iter(_AST_CACHE)))
        _AST_CACHE[source] = ast
        return ast


# ===================================================================================== conversion


def to_cel(value: Any) -> Any:
    """Convert a Python value into a CEL value.

    Supports ``None``, bool, int, float, str, bytes, enums (by value), aware datetimes (timestamp),
    timedeltas (duration), mappings (``None`` values dropped), lists/tuples/sets and pydantic models
    (dumped in Python mode). Raises ``TypeError`` for anything else.
    """
    if value is None or isinstance(value, (*_NUMBERS, celtypes.BoolType, celtypes.StringType)):
        return value
    if isinstance(value, (celtypes.MapType, celtypes.ListType, celtypes.BytesType)):
        return value
    if isinstance(value, (celtypes.TimestampType, celtypes.DurationType)):
        return value
    if isinstance(value, bool):
        return celtypes.BoolType(value)
    if isinstance(value, Enum):
        return to_cel(value.value)
    if isinstance(value, int):
        return celtypes.IntType(value)
    if isinstance(value, float):
        return celtypes.DoubleType(value)
    if isinstance(value, str):
        return celtypes.StringType(value)
    if isinstance(value, bytes):
        return celtypes.BytesType(value)
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise TypeError("naive datetime; policy variables must be timezone-aware UTC")
        return celtypes.TimestampType(value)
    if isinstance(value, timedelta):
        return celtypes.DurationType(value)
    if isinstance(value, BaseModel):
        return to_cel(value.model_dump(mode="python"))
    if isinstance(value, Mapping):
        return celtypes.MapType({to_cel(k): to_cel(v) for k, v in value.items() if v is not None})
    if isinstance(value, (list, tuple)):
        return celtypes.ListType([to_cel(v) for v in value])
    if isinstance(value, (set, frozenset)):
        return celtypes.ListType([to_cel(v) for v in sorted(value, key=repr)])
    raise TypeError(f"cannot pass a {type(value).__name__} to CEL")


def from_cel(value: Any) -> bool | int | float | str | None:
    """Convert a scalar CEL result into a Python value. Raises ``TypeError`` for other types."""
    if value is None:
        return None
    if isinstance(value, celtypes.BoolType):
        return bool(value)
    if isinstance(value, (celtypes.IntType, celtypes.UintType)):
        return int(value)
    if isinstance(value, celtypes.DoubleType):
        return float(value)
    if isinstance(value, celtypes.StringType):
        return str(value)
    raise TypeError(f"unsupported result type {cel_type_name(value)}")


def cel_type_name(value: Any) -> str:
    """CEL-style type name of a value, for error messages (``bool``, ``int``, ``map``, ...)."""
    if isinstance(value, CELEvalError):
        return "error"
    if value is None:
        return "null"
    name = type(value).__name__
    return name[:-4].lower() if name.endswith("Type") else name.lower()


# ===================================================================================== evaluation


def run(
    ast: lark.Tree,
    variables: Mapping[str, Any],
    functions: Mapping[str, CelFunction] | None = None,
    *,
    budget: CelBudget | None = None,
) -> Any:
    """Evaluate ``ast`` (a parsed expression or any sub-tree of one) under ``budget`` (a new one
    with :data:`DEFAULT_LIMITS` when ``None``; pass one to share it across evaluations).

    ``variables`` must already be CEL values (see :func:`to_cel`). Returns the CEL value; raises
    ``CELEvalError`` (or, rarely, another exception from cel-python) when evaluation fails and
    :class:`BudgetExceeded` past the step budget or the deadline.
    """
    runner = _BudgetedRunner(ast, {**COMPARISONS, **(functions or {})}, budget or CelBudget())
    return runner.evaluate(dict(variables))


def arm_function(arms: Mapping[str, Any] | None) -> CelFunction:
    """The ``arm(name)`` extension function over ``{arm name: CEL map}``.

    ``arms=None`` means the hook has no per-arm statistics; every call is then an error, as is a
    call with an unknown arm name (so a typo in a policy shows up instead of reading zeros).
    """

    def arm(*args: Any) -> Any:
        if len(args) != 1 or not isinstance(args[0], celtypes.StringType):
            return CELEvalError("arm() takes one argument, the arm name as a string")
        if arms is None:
            return CELEvalError("arm() has no per-arm statistics in this hook")
        value = arms.get(str(args[0]))
        if value is None:
            return CELEvalError(f"unknown arm {str(args[0])!r}")
        return value

    return arm


_CLASS_RE = re.compile(r"<class 'celpy\.(?:celtypes|evaluation)\.(\w+?)(?:Type)?'>")
_TOKEN_RE = re.compile(r"Token\('RULE', '(\w+)'\)")


def describe_error(exc: BaseException) -> str:
    """A short message for a CEL evaluation failure.

    cel-python embeds the whole activation (every variable value) in some messages; that part is
    cut off so results and events stay small and carry only what the policy author needs.
    """
    if isinstance(exc, CELEvalError):
        message = str(exc.args[0]) if exc.args else "evaluation error"
    elif isinstance(exc, BudgetExceeded):
        message = str(exc)
    elif isinstance(exc, RecursionError):
        message = "expression nested too deeply"
    else:
        message = f"{type(exc).__name__}: {exc}"
    for marker in (" (in activation", " (in container"):
        cut = message.find(marker)
        if cut != -1:
            message = message[:cut]
    message = _CLASS_RE.sub(lambda m: m.group(1).lower(), message)
    message = _TOKEN_RE.sub(r"\1", message)
    message = " ".join(message.split())
    return message if len(message) <= _ERROR_MAX else message[: _ERROR_MAX - 3] + "..."
