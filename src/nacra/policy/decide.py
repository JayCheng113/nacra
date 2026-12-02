"""``stop_when: decided``: can the result of the qualify policies still change?

**Model.** An arm with ``r = ArmStats.remaining`` open trials (pending, stale, infra or not yet run;
failed and quarantined trials are done and stay uncounted) ends in one of the final states "``p``
more genuine passes, ``f`` more genuine fails, the other ``r - p - f`` uncounted" (``p + f <= r``).
In a final state the arm's statistics are::

    genuine_pass + p, genuine_fail + f, void + (r - p - f), infra = stale = pending = remaining = 0

The qualify result is *decided* when it is the same in every combination of the arms' final states,
and an arm is *settled* when its final state does not matter, whatever the other arms do.

**Method.** Evaluating every combination is far too slow with an interpreted CEL (0.1 to 0.4 ms per
evaluation; two arms with 16 open trials each already give 23,409 combinations). The analysis is
exact but much cheaper:

1. Each policy is split into its boolean skeleton (``&&``, ``||``, ``!``, ``?:``, parentheses) and
   *leaves* (every other sub-expression).
2. For each leaf it finds the arms read through ``arm("<literal>")`` (a computed name reads every
   arm) and the fields read right after the call (``arm("a").genuine_pass_rate``). Only final states
   that differ in a field some leaf reads are enumerated.
3. Arms read together by one leaf form a group. For each group the joint final states are
   enumerated and the *signature* (vector of the group's leaf values) of each is recorded. A leaf
   ``arm("a").<field> <op> <expression without arm()>`` is compared in Python; other leaves are
   evaluated with CEL and memoized on the fields they read.
4. Groups share no arm, so every combination of their signatures occurs. Combining the signature
   sets through the skeletons (with CEL's commutative ``&&``/``||``, error-absorbing rules) gives
   exactly the set of results that evaluating every combination would give.

Budgets bound the work. A group that exceeds them is treated as "any value for each of its leaves",
which only makes the answer more conservative (never decided or settled by mistake). Any CEL error
in a reachable final state means "not decided", so a broken policy never stops trials.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import lark
from celpy import celtypes

from nacra.core.models import ArmStats
from nacra.policy import cel
from nacra.policy.results import DecidedResult

__all__ = ["DEFAULT_MAX_EVALUATIONS", "DEFAULT_MAX_SCENARIOS", "PolicyShape", "analyze", "shape_of"]

DEFAULT_MAX_SCENARIOS = 200_000
"""Upper bound on enumerated state combinations (Python work) per analysis."""

DEFAULT_MAX_EVALUATIONS = 1_000
"""Upper bound on CEL evaluations per analysis."""

_UNKNOWN_GROUP_MAX_LEAVES = 6  # an over-budget group contributes up to 3**6 = 729 signatures

Value = bool | None
"""A leaf or skeleton value: ``True``, ``False``, or ``None`` for an error or a non-bool value."""

_PASSTHROUGH = frozenset(
    {
        "expr",
        "conditionalor",
        "conditionaland",
        "relation",
        "addition",
        "multiplication",
        "unary",
        "member",
        "primary",
        "paren_expr",
    }
)
_CALLS = frozenset({"ident_arg", "dot_ident_arg"})
_RELATIONS = {
    "relation_lt": "_<_",
    "relation_le": "_<=_",
    "relation_gt": "_>_",
    "relation_ge": "_>=_",
    "relation_eq": "_==_",
    "relation_ne": "_!=_",
}
_MISSING = object()


class _Abort(Exception):
    """cel-python raised something other than a CEL error; stay conservative."""


# ======================================================================================= skeleton


@dataclass(frozen=True, slots=True)
class _LeafRef:
    index: int

    def value(self, leaves: Sequence[Value], base: int) -> Value:
        return leaves[base + self.index]


@dataclass(frozen=True, slots=True)
class _Not:
    child: _Node

    def value(self, leaves: Sequence[Value], base: int) -> Value:
        v = self.child.value(leaves, base)
        return None if v is None else not v


@dataclass(frozen=True, slots=True)
class _And:
    left: _Node
    right: _Node

    def value(self, leaves: Sequence[Value], base: int) -> Value:
        a = self.left.value(leaves, base)
        b = self.right.value(leaves, base)
        if a is False or b is False:
            return False
        return True if a is True and b is True else None


@dataclass(frozen=True, slots=True)
class _Or:
    left: _Node
    right: _Node

    def value(self, leaves: Sequence[Value], base: int) -> Value:
        a = self.left.value(leaves, base)
        b = self.right.value(leaves, base)
        if a is True or b is True:
            return True
        return False if a is False and b is False else None


@dataclass(frozen=True, slots=True)
class _Cond:
    cond: _Node
    then: _Node
    other: _Node

    def value(self, leaves: Sequence[Value], base: int) -> Value:
        c = self.cond.value(leaves, base)
        if c is True:
            return self.then.value(leaves, base)
        if c is False:
            return self.other.value(leaves, base)
        return None


_Node = _LeafRef | _Not | _And | _Or | _Cond


@dataclass(frozen=True, slots=True)
class _Compare:
    """A leaf ``arm("<arm>").<field> <op> <other>`` (or mirrored) whose ``other`` reads no arm."""

    op: str
    arm: str
    field: str
    other: lark.Tree
    arm_left: bool


@dataclass(frozen=True, slots=True)
class _Leaf:
    tree: lark.Tree  # evaluated on its own: the top of the pass-through chain (cel-python
    #                  evaluates calls and member access from their enclosing primary/member node)
    arms: frozenset[str]  # arms read through arm("<literal>")
    dynamic: bool  # arm() with a computed name: may read any arm
    fields: Mapping[str, frozenset[str] | None]  # fields read per literal arm (None = any)
    compare: _Compare | None


@dataclass(frozen=True, slots=True)
class PolicyShape:
    """The boolean skeleton and the leaves of one policy expression."""

    root: _Node
    leaves: tuple[_Leaf, ...]


def shape_of(ast: lark.Tree) -> PolicyShape:
    """Split a parsed policy into its boolean skeleton and leaves (see the module docstring)."""
    leaves: list[_Leaf] = []
    root = _build(ast, leaves)
    return PolicyShape(root=root, leaves=tuple(leaves))


def _build(tree: lark.Tree, leaves: list[_Leaf]) -> _Node:
    node = tree
    while True:
        children = node.children
        if node.data == "expr" and len(children) == 3:
            return _Cond(*(_build(c, leaves) for c in children))
        if node.data == "conditionalor" and len(children) == 2:
            return _Or(_build(children[0], leaves), _build(children[1], leaves))
        if node.data == "conditionaland" and len(children) == 2:
            return _And(_build(children[0], leaves), _build(children[1], leaves))
        if (
            node.data == "unary"
            and len(children) == 2
            and isinstance(children[0], lark.Tree)
            and children[0].data == "unary_not"
        ):
            return _Not(_build(children[1], leaves))
        if node.data in _PASSTHROUGH and len(children) == 1 and isinstance(children[0], lark.Tree):
            node = children[0]
            continue
        leaves.append(_analyze_leaf(tree, node))
        return _LeafRef(len(leaves) - 1)


# ================================================================================= leaf analysis


def _descend(node: lark.Tree) -> lark.Tree:
    while node.data in _PASSTHROUGH and len(node.children) == 1 and isinstance(node.children[0], lark.Tree):
        node = node.children[0]
    return node


def _ident(node: lark.Tree) -> str | None:
    for child in node.children:
        if isinstance(child, lark.Token) and child.type == "IDENT":
            return str(child)
    return None


_DYNAMIC = object()


def _arm_ref(call: lark.Tree) -> str | object | None:
    """The literal arm name of an ``arm(...)`` call, ``_DYNAMIC`` for a computed name, or ``None``
    when the call is always an error (no or several arguments, a non-string literal)."""
    args = [c for c in call.children if isinstance(c, lark.Tree) and c.data == "exprlist"]
    if not args or len(args[0].children) != 1:
        return None
    arg = args[0].children[0]
    node = _descend(arg)
    if node.data != "literal":
        return _DYNAMIC
    token = node.children[0]
    if not isinstance(token, lark.Token) or token.type not in ("STRING_LIT", "MLSTRING_LIT"):
        return None
    try:
        value = cel.run(arg, {})
    except Exception:
        return None
    return str(value) if isinstance(value, celtypes.StringType) else None


def _is_arm_call(node: lark.Tree) -> bool:
    return node.data in _CALLS and _ident(node) == "arm"


def _reads_arms(tree: lark.Tree) -> bool:
    return any(
        _is_arm_call(n) or (n.data == "member_dot_arg" and _ident(n) == "arm") for n in tree.iter_subtrees()
    )


def _arm_field(node: lark.Tree) -> tuple[str, str] | None:
    node = _descend(node)
    if node.data != "member_dot":
        return None
    call = _descend(node.children[0])
    if not _is_arm_call(call):
        return None
    name = _arm_ref(call)
    field = _ident(node)
    return (name, field) if isinstance(name, str) and field else None


def _compare_of(tree: lark.Tree) -> _Compare | None:
    if tree.data != "relation" or len(tree.children) != 2:
        return None
    op_node, right = tree.children
    if not isinstance(op_node, lark.Tree) or op_node.data not in _RELATIONS:
        return None
    op = _RELATIONS[op_node.data]
    left = op_node.children[0]
    lref, rref = _arm_field(left), _arm_field(right)
    if lref and not rref and not _reads_arms(right):
        return _Compare(op=op, arm=lref[0], field=lref[1], other=right, arm_left=True)
    if rref and not lref and not _reads_arms(left):
        return _Compare(op=op, arm=rref[0], field=rref[1], other=left, arm_left=False)
    return None


def _analyze_leaf(tree: lark.Tree, inner: lark.Tree) -> _Leaf:
    """Analyze one leaf: ``tree`` is the top of its pass-through chain, ``inner`` the node it reaches."""
    calls: list[lark.Tree] = []
    dynamic = False
    field_after: dict[int, str] = {}  # id(arm call) -> field read right after it
    for node in tree.iter_subtrees():
        if _is_arm_call(node):
            calls.append(node)
        elif node.data == "member_dot_arg" and _ident(node) == "arm":
            dynamic = True  # "name".arm() also calls arm()
        elif node.data == "member_dot":
            call = _descend(node.children[0])
            field = _ident(node)
            if _is_arm_call(call) and field:
                field_after[id(call)] = field
    arms: set[str] = set()
    fields: dict[str, set[str] | None] = {}
    for call in calls:
        ref = _arm_ref(call)
        if ref is _DYNAMIC:
            dynamic = True
        elif isinstance(ref, str):
            arms.add(ref)
            field = field_after.get(id(call))
            known = fields.get(ref, set())
            fields[ref] = None if field is None or known is None else known | {field}
    return _Leaf(
        tree=tree,
        arms=frozenset(arms),
        dynamic=dynamic,
        fields={a: (frozenset(f) if f is not None else None) for a, f in fields.items()},
        compare=None if dynamic else _compare_of(inner),
    )


# ================================================================================ final states


def _dimension(fields: frozenset[str] | None) -> str:
    """Which outcome counts the read fields depend on: none, p, f, s (= p + f) or pf (both)."""
    if fields is None:
        return "pf"
    needs: set[str] = set()
    for name in fields:
        if name == "genuine_pass":
            needs.add("p")
        elif name == "genuine_fail":
            needs.add("f")
        elif name in ("genuine", "void"):
            needs.add("s")
        elif name == "genuine_pass_rate":
            needs.update(("p", "s"))
        # every other field is the same in all final states
    if not needs:
        return "none"
    return next(iter(needs)) if len(needs) == 1 else "pf"


def _state_count(stats: ArmStats | None, fields: frozenset[str] | None) -> int:
    if stats is None or stats.remaining == 0:
        return 1
    r = stats.remaining
    return {"none": 1, "p": r + 1, "f": r + 1, "s": r + 1, "pf": (r + 1) * (r + 2) // 2}[_dimension(fields)]


def _final(base: Mapping[str, Any], stats: ArmStats, p: int, f: int) -> dict[str, Any]:
    r = stats.remaining
    passes = stats.genuine_pass + p
    fails = stats.genuine_fail + f
    genuine = passes + fails
    void = stats.void + r - p - f
    return {
        **base,
        "genuine_pass": passes,
        "genuine_fail": fails,
        "genuine": genuine,
        "void": void,
        "infra": 0,
        "stale": 0,
        "pending": 0,
        "genuine_pass_rate": passes / genuine if genuine else -1.0,
        "remaining": max(0, stats.planned - genuine - void - stats.failed - stats.quarantined),
    }


def final_states(stats: ArmStats, fields: frozenset[str] | None = None) -> Iterator[dict[str, Any]]:
    """The ``ArmStats.cel_value()`` maps of an arm's final states, one per distinct value of ``fields``."""
    base = stats.cel_value()
    r = stats.remaining
    if r == 0:
        yield base
        return
    dim = _dimension(fields)
    if dim == "none":
        pairs: Iterator[tuple[int, int]] = iter([(0, 0)])
    elif dim in ("p", "s"):
        pairs = ((p, 0) for p in range(r + 1))
    elif dim == "f":
        pairs = ((0, f) for f in range(r + 1))
    else:
        pairs = ((p, f) for p in range(r + 1) for f in range(r + 1 - p))
    for p, f in pairs:
        yield _final(base, stats, p, f)


class _State:
    """One final state of an arm (``py=None``: the arm is unknown, ``arm()`` fails for it)."""

    __slots__ = ("_cel", "py")

    def __init__(self, py: dict[str, Any] | None) -> None:
        self.py = py
        self._cel: Any = None

    def cel(self) -> Any:
        if self._cel is None:
            self._cel = cel.to_cel(self.py)
        return self._cel


def _project(state: _State, fields: frozenset[str] | None) -> Any:
    if state.py is None:
        return None
    if fields is None:
        return tuple(sorted(state.py.items()))
    return tuple(state.py.get(f) for f in sorted(fields))


# =================================================================================== evaluation


class _Budget:
    def __init__(self, scenarios: int, evaluations: int, limits: cel.CelLimits = cel.DEFAULT_LIMITS) -> None:
        self.scenarios_left = scenarios
        self.evaluations_left = evaluations
        self.scenarios = 0
        self.evaluations = 0
        self.limits = limits
        self.deadline = time.monotonic() + limits.timeout_s  # one deadline for the whole analysis

    def step_budget(self) -> cel.CelBudget:
        """The step budget of one evaluation, under the analysis's deadline."""
        return cel.CelBudget(self.limits, deadline=self.deadline)

    def evaluation(self, *, force: bool = False) -> bool:
        if self.evaluations_left <= 0 and not force:
            return False
        self.evaluations_left -= 1
        self.evaluations += 1
        return True

    def spend_scenarios(self, n: int) -> bool:
        if n > self.scenarios_left:
            return False
        self.scenarios_left -= n
        self.scenarios += n
        return True


def _as_value(result: Any) -> Value:
    return bool(result) if isinstance(result, celtypes.BoolType) else None


def _eval_tree(
    tree: lark.Tree, variables: Mapping[str, Any], arm_maps: Mapping[str, Any], budget: _Budget
) -> Any:
    try:
        return cel.run(tree, variables, {"arm": cel.arm_function(arm_maps)}, budget=budget.step_budget())
    except cel.CELEvalError as exc:
        return exc
    except Exception as exc:  # also cel.BudgetExceeded: not decided
        raise _Abort from exc


def _compare(cmp: _Compare, state: _State, other: Any) -> Value:
    if state.py is None or isinstance(other, cel.CELEvalError) or cmp.field not in state.py:
        return None
    value = cel.to_cel(state.py[cmp.field])
    fn = cel.COMPARISONS[cmp.op]
    try:
        result = fn(value, other) if cmp.arm_left else fn(other, value)
    except TypeError:
        return None
    except Exception as exc:
        raise _Abort from exc
    return _as_value(result)


@dataclass(slots=True)
class _Group:
    """One group of arms that leaves read together, and what its final states look like to them."""

    arms: list[str]
    leaves: list[int]
    counts: list[int]  # final states per arm (after merging states no leaf can tell apart)
    signatures: list[tuple[Value, ...]]  # distinct leaf-value vectors
    state_signature: dict[tuple[int, ...], int] | None  # state index per arm -> signature index
    exact: bool = True  # False: signatures are "any value per leaf" (over budget)


def _group_fields(name: str, leaf_ids: Sequence[int], leaves: Sequence[_Leaf]) -> frozenset[str] | None:
    """Fields of arm ``name`` that the group's leaves read (None: any field)."""
    acc: set[str] = set()
    for li in leaf_ids:
        leaf = leaves[li]
        if leaf.dynamic:
            return None
        if name in leaf.fields:
            read = leaf.fields[name]
            if read is None:
                return None
            acc |= read
    return frozenset(acc)


def _evaluate_group(
    arm_names: list[str],
    leaf_ids: list[int],
    leaves: Sequence[_Leaf],
    arms: Mapping[str, ArmStats],
    variables: Mapping[str, Any],
    budget: _Budget,
) -> _Group:
    """Enumerate the joint final states of one group and record each state's leaf values."""
    fields = {a: _group_fields(a, leaf_ids, leaves) for a in arm_names}
    counts = [_state_count(arms.get(a), fields[a]) for a in arm_names]

    def over_budget() -> _Group:
        if len(leaf_ids) > _UNKNOWN_GROUP_MAX_LEAVES:
            raise _Abort
        signatures = list(itertools.product((True, False, None), repeat=len(leaf_ids)))
        return _Group(arm_names, leaf_ids, counts, signatures, None, exact=False)

    if not budget.spend_scenarios(math.prod(counts)):
        return over_budget()
    states = [
        [_State(py) for py in final_states(arms[a], fields[a])] if a in arms else [_State(None)]
        for a in arm_names
    ]
    position = {a: i for i, a in enumerate(arm_names)}

    constants: dict[int, Any] = {}
    for li in leaf_ids:
        cmp = leaves[li].compare
        if cmp is not None:
            budget.evaluation(force=True)  # one per comparison leaf; never starved by other groups
            constants[li] = _eval_tree(cmp.other, variables, {}, budget)

    memo: dict[tuple[Any, ...], Value] = {}
    index: dict[tuple[Value, ...], int] = {}
    state_signature: dict[tuple[int, ...], int] = {}
    for combo in itertools.product(*(range(n) for n in counts)):
        signature: list[Value] = []
        for li in leaf_ids:
            leaf = leaves[li]
            cmp = leaf.compare
            if cmp is not None:
                arm_state = states[position[cmp.arm]][combo[position[cmp.arm]]]
                raw = arm_state.py.get(cmp.field, _MISSING) if arm_state.py is not None else None
                value = memo.get((li, raw), _MISSING)  # the result depends on the field value only
                if value is _MISSING:
                    value = memo[(li, raw)] = _compare(cmp, arm_state, constants[li])
                signature.append(value)  # type: ignore[arg-type]
                continue
            read = arm_names if leaf.dynamic else sorted(leaf.arms)
            read_states = [states[position[a]][combo[position[a]]] for a in read]
            key = (
                li,
                tuple(
                    _project(st, None if leaf.dynamic else leaf.fields.get(a))
                    for a, st in zip(read, read_states, strict=True)
                ),
            )
            value = memo.get(key, _MISSING)
            if value is _MISSING:
                if not budget.evaluation():
                    return over_budget()
                maps = {a: st.cel() for a, st in zip(read, read_states, strict=True) if st.py is not None}
                value = _as_value(_eval_tree(leaf.tree, variables, maps, budget))
                memo[key] = value
            signature.append(value)  # type: ignore[arg-type]
        state_signature[combo] = index.setdefault(tuple(signature), len(index))
    return _Group(arm_names, leaf_ids, counts, list(index), state_signature)


def _settled_arms(group: _Group, classes: Sequence[int]) -> list[str]:
    """Arms of ``group`` whose final state cannot change the result.

    ``classes[si]`` identifies the signatures that give the same result in every combination with the
    other groups. An arm is settled when, for every fixed state of the group's other arms, all its own
    states lead to signatures of one class.
    """
    out: list[str] = []
    for k, name in enumerate(group.arms):
        if group.counts[k] == 1:
            out.append(name)
        elif group.state_signature is None:
            if len(set(classes)) == 1:
                out.append(name)
        else:
            seen: dict[tuple[int, ...], int] = {}
            for combo, si in group.state_signature.items():
                rest = combo[:k] + combo[k + 1 :]
                if seen.setdefault(rest, classes[si]) != classes[si]:
                    break
            else:
                out.append(name)
    return out


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def analyze(
    shapes: Sequence[PolicyShape],
    arms: Mapping[str, ArmStats],
    variables: Mapping[str, Any],
    *,
    policy_hashes: Sequence[str] = (),
    max_scenarios: int = DEFAULT_MAX_SCENARIOS,
    max_evaluations: int = DEFAULT_MAX_EVALUATIONS,
    limits: cel.CelLimits = cel.DEFAULT_LIMITS,
) -> DecidedResult:
    """Decide the conjunction of ``shapes`` (all qualify policies true) over the arms' final states.

    ``variables`` are the CEL-converted context variables (constant across final states). Each
    evaluation has ``limits.max_steps`` steps and the whole analysis one ``limits.timeout_s``
    deadline; past either it is not decided.
    """
    hashes = list(policy_hashes)
    if not shapes:
        return DecidedResult(decided=False, policy_hashes=hashes)

    leaves: list[_Leaf] = []
    bases: list[int] = []
    for shape in shapes:
        bases.append(len(leaves))
        leaves.extend(shape.leaves)

    leaf_arms: list[frozenset[str]] = [
        leaf.arms | frozenset(arms) if leaf.dynamic else leaf.arms for leaf in leaves
    ]
    referenced = sorted({a for read in leaf_arms for a in read if a in arms})

    uf = _UnionFind()
    for read in leaf_arms:
        ordered = sorted(read)
        for a in ordered:
            uf.find(a)
        for a, b in itertools.pairwise(ordered):
            uf.union(a, b)
    group_index: dict[str | None, int] = {}
    group_arms: list[list[str]] = []
    group_leaves: list[list[int]] = []
    for li, read in enumerate(leaf_arms):
        root = uf.find(min(read)) if read else None
        if root not in group_index:
            group_index[root] = len(group_arms)
            group_arms.append([])
            group_leaves.append([])
        group_leaves[group_index[root]].append(li)
    for name in uf.parent:
        group_arms[group_index[uf.find(name)]].append(name)
    for names in group_arms:
        names.sort()

    budget = _Budget(max_scenarios, max_evaluations, limits)

    def not_decided() -> DecidedResult:
        return DecidedResult(
            decided=False,
            referenced=referenced,
            exhaustive=False,
            scenarios=budget.scenarios,
            evaluations=budget.evaluations,
            policy_hashes=hashes,
        )

    def cost(gi: int) -> int:
        return math.prod(
            _state_count(arms.get(a), _group_fields(a, group_leaves[gi], leaves)) for a in group_arms[gi]
        )

    evaluated: dict[int, _Group] = {}
    try:
        for gi in sorted(range(len(group_arms)), key=cost):  # cheap groups first: they rarely run out
            evaluated[gi] = _evaluate_group(group_arms[gi], group_leaves[gi], leaves, arms, variables, budget)
    except _Abort:
        return not_decided()
    groups = [evaluated[gi] for gi in range(len(group_arms))]

    sizes = [len(g.signatures) for g in groups]
    if not budget.spend_scenarios(math.prod(sizes)):
        return not_decided()

    # Every combination of group signatures occurs (groups share no arm). For each group and each of
    # its signatures, collect the results over all combinations of the other groups, in a fixed order.
    finals: set[Value] = set()
    vectors: list[list[list[Value]]] = [[[] for _ in g.signatures] for g in groups]
    values: list[Value] = [None] * len(leaves)
    for combo in itertools.product(*(range(n) for n in sizes)):
        for group, si in zip(groups, combo, strict=True):
            for li, v in zip(group.leaves, group.signatures[si], strict=True):
                values[li] = v
        per_policy = [shape.root.value(values, base) for shape, base in zip(shapes, bases, strict=True)]
        result: Value = None if any(v is None for v in per_policy) else all(per_policy)
        finals.add(result)
        for gi, si in enumerate(combo):
            vectors[gi][si].append(result)

    settled: set[str] = set()
    for group, group_vectors in zip(groups, vectors, strict=True):
        class_of: dict[tuple[Value, ...], int] = {}
        classes = [class_of.setdefault(tuple(v), len(class_of)) for v in group_vectors]
        settled.update(a for a in _settled_arms(group, classes) if a in arms)

    decided = len(finals) == 1 and None not in finals
    return DecidedResult(
        decided=decided,
        qualified=next(iter(finals)) if decided else None,
        referenced=referenced,
        settled=sorted(settled & set(referenced)),
        exhaustive=all(g.exact for g in groups),
        scenarios=budget.scenarios,
        evaluations=budget.evaluations,
        policy_hashes=hashes,
    )
