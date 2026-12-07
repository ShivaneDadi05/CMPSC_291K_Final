"""Non-learning policies, played through the same environment as the agent.

random_policy: uniform over legal moves; stops with probability p_stop per
    step, or when nothing is left.
greedy_policy: tries every legal action, takes the one that lowers cost most;
    stops when no action lowers it. Never takes an uphill step, which is
    exactly what the agent is meant to learn to do when it pays.
"""
from __future__ import annotations

import math
import random

from .env import STOP, CompilerEnv


def run_episode(env: CompilerEnv, policy, **reset_kwargs) -> dict:
    s = env.reset(**reset_kwargs)
    start = s.cost
    total, done = 0.0, False
    while not done:
        s, r, done = env.step(policy(env))
        total += r
    return dict(start=start, end=s.cost, ret=total, steps=s.steps,
                history=list(s.history), dag=s.dag, N=s.N, t_react=s.t_react)


def random_policy(rng: random.Random | None = None, p_stop: float = 0.05):
    rng = rng or random.Random()

    def act(env: CompilerEnv):
        moves = [a for a in env.actions() if a != STOP]
        if not moves or rng.random() < p_stop:
            return STOP
        return rng.choice(moves)
    return act


def greedy_policy(tol: float = 1e-9):
    def act(env: CompilerEnv):
        best, best_gain = STOP, tol
        logc = math.log(env.state.cost["C"])
        for a in env.actions():
            if a == STOP:
                continue
            _, cost = env.lookahead(a)
            gain = logc - math.log(cost["C"])
            if gain > best_gain:
                best, best_gain = a, gain
        return best
    return act


def canonical_key(dag) -> tuple:
    """A key that is equal for circuits that differ only in node ids or in
    which wire id an ancilla got. Gates are listed in a topological order with
    ties broken by node id, ancilla wires renamed by first appearance. Two
    orderings of the same circuit can still give different keys; that only
    costs extra search, never a wrong answer."""
    gates = dag.to_gates()
    names: dict[int, int] = {w: w for w in dag.inputs}
    out = []
    for g in gates:
        for w in (*g["controls"], g["target"]):
            if w not in names:
                names[w] = len(names)
        out.append((g["kind"], names[g["target"]], tuple(sorted(names[c] for c in g["controls"])),
                    g["k"], g["num"], g["basis"], g["is_and"], g["cond"], g["clean"]))
    return tuple(out)


def exhaustive(env: CompilerEnv, max_states: int = 50_000, **reset_kwargs) -> dict:
    """Every circuit reachable from the start by legal moves, for one context.
    Since the agent may stop anywhere, the optimum is the cheapest reachable
    circuit. complete=False means max_states was hit and best is only a bound."""
    s = env.reset(**reset_kwargs)
    start = s.cost
    seen = {canonical_key(s.dag)}
    frontier = [s.dag]
    best_C, best_dag = start["C"], s.dag
    while frontier and len(seen) < max_states:
        dag = frontier.pop()
        env.state.dag = dag
        for a in env.actions():
            if a == STOP:
                continue
            new, cost = env.lookahead(a)
            key = canonical_key(new)
            if key in seen:
                continue
            seen.add(key)
            frontier.append(new)
            if cost["C"] < best_C:
                best_C, best_dag = cost["C"], new
    env.state.dag = s.dag
    return dict(start=start, best_C=best_C, ret=math.log(start["C"] / best_C),
                dag=best_dag, n_states=len(seen), complete=not frontier)