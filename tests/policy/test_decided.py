"""``stop_when: decided``: the analysis must agree with evaluating every combination of final states."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from typing import Any

import pytest

from nacra.core.models import ArmStats, Policy, StopWhen
from nacra.policy import CelPolicyEngine, make_policy
from nacra.policy.decide import final_states


def stats(arm: str, planned: int = 0, passes: int = 0, fails: int = 0, **kw: int) -> ArmStats:
    return ArmStats(arm=arm, planned=planned, genuine_pass=passes, genuine_fail=fails, **kw)


def finals(s: ArmStats) -> list[ArmStats]:
    """Every final state of an arm, as ArmStats, without any of the analysis' shortcuts."""
    r = s.remaining
    if r == 0:
        return [s]
    return [
        ArmStats(
            arm=s.arm,
            task=s.task,
            planned=s.planned,
            genuine_pass=s.genuine_pass + p,
            genuine_fail=s.genuine_fail + f,
            void=s.void + r - p - f,
        )
        for p in range(r + 1)
        for f in range(r + 1 - p)
    ]


def brute_force(
    engine: CelPolicyEngine, policies: Sequence[Policy], arms: Mapping[str, ArmStats], ctx: Mapping[str, Any]
) -> tuple[bool, set[Any], set[str]]:
    names = sorted(arms)
    states = [finals(arms[n]) for n in names]
    results: set[Any] = set()
    by_arm: list[dict[tuple[int, ...], set[Any]]] = [{} for _ in names]
    for combo in itertools.product(*(range(len(s)) for s in states)):
        scenario = {n: states[i][combo[i]] for i, n in enumerate(names)}
        values = [engine.evaluate(p, ctx, scenario).value for p in policies]
        q = None if any(v is None for v in values) else all(values)
        results.add(q)
        for i in range(len(names)):
            by_arm[i].setdefault(combo[:i] + combo[i + 1 :], set()).add(q)
    settled = {n for i, n in enumerate(names) if all(len(v) == 1 for v in by_arm[i].values())}
    decided = len(results) == 1 and None not in results
    return decided, results, settled


POLICIES = {
    "either_low": (
        'arm("model-a").genuine_pass_rate <= params.x || arm("model-b").genuine_pass_rate <= params.y'
    ),
    "example_band": (
        'arm("model-a").genuine > 0 && arm("model-b").genuine > 0 && '
        '(arm("model-a").genuine_pass_rate <= params.x || arm("model-b").genuine_pass_rate <= params.y)'
    ),
    "two_sided": 'arm("model-a").genuine_pass_rate >= 0.25 && arm("model-a").genuine_pass_rate <= 0.75',
    "arithmetic": 'arm("model-a").genuine_pass * 4 >= arm("model-a").genuine * 3',
    "cross_arm": 'arm("model-a").genuine_pass > arm("model-b").genuine_pass',
    "ternary": (
        'arm("model-a").genuine >= 3 ? arm("model-a").genuine_pass_rate > 0.5 '
        ': arm("model-b").genuine_pass >= 1'
    ),
    "not_void": '!(arm("model-a").void > 1) && arm("model-b").genuine_fail <= 1',
    "div_zero": 'arm("model-a").genuine_pass / arm("model-a").genuine > 0',
    "dynamic": '["model-a", "model-b"].all(n, arm(n).genuine_pass >= 1)',
    "param_gate": 'params.enabled && arm("model-a").genuine_pass >= 2',
    "has_field": 'has(arm("model-a").void) && arm("model-a").genuine_fail < 2',
    "unknown_arm": 'arm("model-z").genuine > 0 || arm("model-a").genuine_pass >= 1',
    "sentinel": 'arm("model-a").genuine_pass_rate == -1.0 || arm("model-b").genuine >= 2',
    "mirrored": '1 <= arm("model-b").genuine_pass && 2.0 > arm("model-a").genuine_fail',
}

STATES = {
    "open": {"model-a": stats("model-a", 4, 1, 1), "model-b": stats("model-b", 3)},
    "a_done": {"model-a": stats("model-a", 3, 3), "model-b": stats("model-b", 3, 0, 2)},
    "mixed": {"model-a": stats("model-a", 5, 0, 0, void=1, pending=2), "model-b": stats("model-b", 2, 1)},
    "empty_a": {"model-a": stats("model-a", 0), "model-b": stats("model-b", 3, 1, 1, infra=1)},
}

CTX = {"params": {"x": 0.5, "y": 0.4, "enabled": True}}


@pytest.mark.parametrize("state", sorted(STATES))
@pytest.mark.parametrize("name", sorted(POLICIES))
def test_matches_brute_force(engine: CelPolicyEngine, name: str, state: str) -> None:
    policies = [make_policy(name, "qualify", POLICIES[name])]
    arms = STATES[state]
    decided, results, settled = brute_force(engine, policies, arms, CTX)
    got = engine.decide(policies, arms, CTX)
    assert got.exhaustive
    assert got.decided is decided, (results, got)
    if decided:
        assert {got.qualified} == results
    assert set(got.settled) == settled & set(got.referenced)


@pytest.mark.parametrize("state", sorted(STATES))
def test_several_policies_match_brute_force(engine: CelPolicyEngine, state: str) -> None:
    policies = [
        make_policy("a", "qualify", POLICIES["either_low"]),
        make_policy("b", "qualify", POLICIES["not_void"]),
        make_policy("c", "qualify", 'params.enabled || arm("model-a").genuine > 100'),
    ]
    arms = STATES[state]
    decided, _, settled = brute_force(engine, policies, arms, CTX)
    got = engine.decide(policies, arms, CTX)
    assert got.decided is decided
    assert set(got.settled) == settled & set(got.referenced)
    assert got.policy_hashes == [p.hash for p in policies]


def test_final_states_cover_every_outcome() -> None:
    s = stats("model-a", planned=5, passes=1, fails=1, pending=2, stale=1)
    states = list(final_states(s))
    assert len(states) == (3 + 1) * (3 + 2) // 2
    assert {(v["genuine_pass"], v["genuine_fail"], v["void"]) for v in states} == {
        (x.genuine_pass, x.genuine_fail, x.void) for x in finals(s)
    }
    assert all(v["remaining"] == 0 and v["pending"] == 0 and v["stale"] == 0 for v in states)
    assert sorted(states, key=repr) == sorted((x.cel_value() for x in finals(s)), key=repr)
    # reading one count needs one dimension only
    assert len(list(final_states(s, frozenset({"genuine_pass"})))) == 4
    assert len(list(final_states(s, frozenset({"planned"})))) == 1


def test_settled_arm_before_the_result_is_decided(engine: CelPolicyEngine) -> None:
    # model-a can no longer get its pass rate down to x; model-b still decides the result.
    policies = [make_policy("either_low", "qualify", POLICIES["either_low"])]
    arms = {"model-a": stats("model-a", 10, 8), "model-b": stats("model-b", 4)}
    got = engine.decide(policies, arms, CTX)
    assert not got.decided and got.settled == ["model-a"] and got.referenced == ["model-a", "model-b"]
    stop = engine.stop(StopWhen(mode="decided"), policies, arms, CTX)
    assert stop.stop is False and stop.stop_arms == ["model-a"]


def test_decided_at_scale_is_cheap(engine: CelPolicyEngine) -> None:
    # 16 of 128 trials per arm done; model-a cannot exceed rate 0.5 any more -> qualified.
    policies = [make_policy("either_low", "qualify", POLICIES["either_low"])]
    arms = {"model-a": stats("model-a", 128, 0, 16), "model-b": stats("model-b", 128, 8, 8)}
    arms["model-a"] = stats("model-a", 40, 4, 20)  # at most 20/40 = 0.5 passes
    got = engine.decide(policies, arms, CTX)
    assert got.decided and got.qualified is True and got.exhaustive
    assert got.evaluations < 10  # comparisons with arm-free sides are done without CEL
    assert got.settled == ["model-a", "model-b"]


def test_unread_arms_are_never_settled(engine: CelPolicyEngine) -> None:
    policies = [make_policy("q", "qualify", 'arm("model-a").genuine_pass >= 1')]
    arms = {"model-a": stats("model-a", 2, 1), "model-c": stats("model-c", 2)}
    got = engine.decide(policies, arms, CTX)
    assert got.decided and got.referenced == ["model-a"] and got.settled == ["model-a"]


def test_constant_policy_is_decided_but_stops_no_arm(engine: CelPolicyEngine) -> None:
    policies = [make_policy("q", "qualify", "params.enabled")]
    got = engine.decide(policies, {"model-a": stats("model-a", 4)}, CTX)
    assert got.decided and got.qualified is True and got.settled == [] and got.referenced == []


def test_errors_are_never_decided(engine: CelPolicyEngine) -> None:
    arms = {"model-a": stats("model-a", 2, 2)}
    typo = [make_policy("q", "qualify", 'arm("modle-a").genuine_pass >= 1')]
    assert engine.decide(typo, arms, CTX).decided is False
    broken = [make_policy("q", "qualify", "arm(")]
    assert engine.decide(broken, arms, CTX).decided is False
    assert engine.decide([], arms, CTX).decided is False


def test_budget_exceeded_is_conservative() -> None:
    small = CelPolicyEngine(max_decided_evaluations=2)
    policies = [make_policy("arithmetic", "qualify", POLICIES["arithmetic"])]
    arms = {"model-a": stats("model-a", 6, 5)}  # decided either way, but needs 3 CEL evaluations
    assert CelPolicyEngine().decide(policies, arms, CTX).decided is True
    got = small.decide(policies, arms, CTX)
    assert got.decided is False and got.exhaustive is False
    tiny = CelPolicyEngine(max_decided_scenarios=5)
    two_sided = [make_policy("two_sided", "qualify", POLICIES["two_sided"])]
    got = tiny.decide(two_sided, {"model-a": stats("model-a", 9)}, CTX)
    assert got.decided is False and got.exhaustive is False


def test_over_budget_group_still_lets_other_arms_settle() -> None:
    engine = CelPolicyEngine(max_decided_evaluations=4)
    source = 'arm("model-a").genuine_pass * 2 > arm("model-a").genuine || arm("model-b").genuine_pass >= 1'
    arms = {"model-a": stats("model-a", 8), "model-b": stats("model-b", 2, 1)}
    got = engine.decide([make_policy("q", "qualify", source)], arms, CTX)
    # model-b already has a pass, so the whole thing is true whatever model-a does
    assert got.decided and got.qualified is True and not got.exhaustive


# ------------------------------------------------------------------------------- random policies

_FIELDS = ["genuine_pass", "genuine_fail", "genuine", "void", "genuine_pass_rate", "remaining", "planned"]
_OPS = ["<", "<=", ">", ">=", "==", "!="]
_CONSTS = ["0", "1", "2", "0.5", "0.25", "-1.0", "params.x", "params.n"]


def _random_leaf(rng: random.Random) -> str:
    arm = rng.choice(["model-a", "model-b"])
    other = "model-b" if arm == "model-a" else "model-a"
    field = rng.choice(_FIELDS)
    pick = rng.randrange(8)
    if pick <= 2:
        return f'arm("{arm}").{field} {rng.choice(_OPS)} {rng.choice(_CONSTS)}'
    if pick == 3:
        return f'{rng.choice(_CONSTS)} {rng.choice(_OPS)} arm("{arm}").{field}'
    if pick == 4:
        return f'arm("{arm}").genuine_pass * {rng.randint(1, 3)} {rng.choice(_OPS)} arm("{arm}").genuine'
    if pick == 5:
        return f'arm("{arm}").{field} {rng.choice(_OPS)} arm("{other}").{rng.choice(_FIELDS)}'
    if pick == 6:
        return rng.choice(["params.flag", '"x" < 1', 'arm("model-z").genuine > 0', f'has(arm("{arm}").void)'])
    return f'arm("{arm}").genuine_pass / arm("{arm}").genuine > 0'


def _random_expr(rng: random.Random, depth: int) -> str:
    if depth == 0 or rng.random() < 0.3:
        return _random_leaf(rng)
    pick = rng.randrange(4)
    if pick == 0:
        return f"({_random_expr(rng, depth - 1)}) && ({_random_expr(rng, depth - 1)})"
    if pick == 1:
        return f"({_random_expr(rng, depth - 1)}) || ({_random_expr(rng, depth - 1)})"
    if pick == 2:
        return f"!({_random_expr(rng, depth - 1)})"
    a, b, c = (_random_expr(rng, depth - 1) for _ in range(3))
    return f"({a}) ? ({b}) : ({c})"


def _random_stats(rng: random.Random, arm: str) -> ArmStats:
    planned = rng.randint(0, 3)
    passes = rng.randint(0, planned)
    fails = rng.randint(0, planned - passes)
    return stats(arm, planned, passes, fails, pending=rng.randint(0, planned - passes - fails))


@pytest.mark.parametrize("seed", range(40))
def test_random_policies_match_brute_force(engine: CelPolicyEngine, seed: int) -> None:
    rng = random.Random(seed)
    policies = [make_policy(f"p{i}", "qualify", _random_expr(rng, 3)) for i in range(rng.randint(1, 2))]
    arms = {"model-a": _random_stats(rng, "model-a"), "model-b": _random_stats(rng, "model-b")}
    ctx = {"params": {"x": 0.5, "n": 1, "flag": rng.random() < 0.5}}
    decided, results, settled = brute_force(engine, policies, arms, ctx)
    got = engine.decide(policies, arms, ctx)
    sources = [p.source for p in policies]
    assert got.exhaustive, sources
    assert got.decided is decided, (sources, arms, results)
    if decided:
        assert {got.qualified} == results
    assert set(got.settled) == settled & set(got.referenced), (sources, arms)


def test_failed_and_quarantined_trials_are_done_and_uncounted(engine: CelPolicyEngine) -> None:
    """A failed or quarantined trial is no longer remaining: it can never add a pass or a fail."""
    two_fails = make_policy("two_fails", "qualify", 'arm("a").genuine_fail >= 2')
    still_open = {"a": stats("a", planned=3, passes=1)}
    assert still_open["a"].remaining == 2 and not engine.decided([two_fails], still_open, {})
    for ended in ({"failed": 1}, {"quarantined": 1}):
        arms = {"a": stats("a", planned=3, passes=1, **ended)}
        assert arms["a"].remaining == 1 and arms["a"].pending == 0
        assert engine.decided([two_fails], arms, {})  # at most one more fail: qualify stays false
        assert all(state["remaining"] == 0 for state in final_states(arms["a"]))
