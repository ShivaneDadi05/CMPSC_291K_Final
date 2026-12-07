import math
import random

import pytest

from ..baselines import greedy_policy, random_policy, run_episode
from ..circuits import X, qft, textbook_adder, to_dag
from ..cost import analyse
from ..env import STOP, CompilerEnv


def fanout(k):
    gates = []
    for j in range(k):
        gates += [X(2 + j, 0, 1), X(2 + k, 0)]
    return to_dag(gates, n_inputs=3 + k)


CIRCUITS = [lambda: textbook_adder(3), lambda: fanout(3),
            lambda: qft(3, swaps=False, measure=True)]


def test_reset_samples_a_context_and_scores():
    env = CompilerEnv(CIRCUITS, seed=0)
    s = env.reset()
    assert s.N > s.cost["Q"] and 0.2 <= s.t_react <= 5
    assert STOP in env.actions()


def test_returns_telescope():
    env = CompilerEnv(CIRCUITS, seed=1, verify_at_end=True)
    for k in range(6):
        out = run_episode(env, random_policy(random.Random(k)))
        assert math.isclose(out["ret"], math.log(out["start"]["C"] / out["end"]["C"]),
                            rel_tol=1e-9, abs_tol=1e-9)


def test_lookahead_does_not_change_state():
    env = CompilerEnv(CIRCUITS, seed=2)
    s = env.reset(circuit=CIRCUITS[0])
    before = len(s.dag.nodes)
    for a in env.actions():
        env.lookahead(a)
    assert len(env.state.dag.nodes) == before


@pytest.mark.parametrize("n", [3, 4, 5])
def test_greedy_reaches_gidney_on_adder(n):
    env = CompilerEnv([lambda: textbook_adder(n)], seed=n, verify_at_end=True)
    out = run_episode(env, greedy_policy())
    assert analyse(out["dag"], 1.0)["n_T"] == 4 * (n - 1)
    assert out["ret"] > 0


def test_episodes_end_and_verify():
    env = CompilerEnv(CIRCUITS, seed=3, verify_at_end=True)
    for k in range(9):
        out = run_episode(env, random_policy(random.Random(k), p_stop=0.0))
        assert out["steps"] <= env.max_steps


from ..baselines import exhaustive
from ..verify import equivalent


@pytest.mark.parametrize("make", CIRCUITS)
def test_exhaustive_bounds_greedy_and_random(make):
    env = CompilerEnv([make], seed=0)
    ctx = dict(circuit=make, N=env.reset(circuit=make).cost["Q"] + 10, t_react=1.0)
    ex = exhaustive(env, **ctx)
    assert ex["complete"]
    g = run_episode(env, greedy_policy(), **ctx)["ret"]
    r = run_episode(env, random_policy(random.Random(0)), **ctx)["ret"]
    assert ex["ret"] >= g - 1e-9 and ex["ret"] >= r - 1e-9
    assert equivalent(make(), ex["dag"])