"""The compilation game.

State: the circuit DAG plus the machine (N, t_react). Actions: (move index,
site) pairs that are legal now, plus STOP. A step applies the move to a copy,
runs the automatic passes, and re-scores. Reward: log C_before - log C_after,
so the return of an episode is log(C_start / C_end).

The machine is sampled relative to the starting circuit: N = Q_0 + spare, with
spare and t_react log-uniform over ranges where the two runtime terms of the
cost model cross (see cost.py).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from .cost import Params, evaluate
from .dag import CircuitDAG
from .encode import Obs, encode
from .moves import MOVES
from .passes import cancel_merge, insert_mx_at_clean_releases
from .verify import equivalent

STOP = (-1, -1)


def prepare(dag: CircuitDAG, cancel: bool = True) -> CircuitDAG:
    """Automatic passes run at reset and after every move. cancel=False turns
    the cancel/merge pass off (for the ablation)."""
    dag = insert_mx_at_clean_releases(dag)
    return cancel_merge(dag) if cancel else dag


@dataclass
class State:
    dag: CircuitDAG
    N: float
    t_react: float
    cost: dict
    steps: int = 0
    history: list = field(default_factory=list)


class CompilerEnv:
    def __init__(self, circuits, params: Params = Params(),
                 spare_range=(2.0, 500.0), t_react_range=(0.2, 5.0),
                 max_steps: int = 200, verify_at_end: bool = False, seed=None,
                 cancel_merge: bool = True):
        """circuits: a list of CircuitDAGs or zero-argument functions returning one."""
        self.circuits = list(circuits)
        self.params = params
        self.spare_range = spare_range
        self.t_react_range = t_react_range
        self.max_steps = max_steps
        self.verify_at_end = verify_at_end
        self.cancel_merge = cancel_merge
        self.rng = random.Random(seed)
        self.state: State | None = None
        self.original: CircuitDAG | None = None

    # ---------- episode control ----------

    def _loguniform(self, lo: float, hi: float) -> float:
        return math.exp(self.rng.uniform(math.log(lo), math.log(hi)))

    def reset(self, circuit=None, N=None, t_react=None) -> State:
        c = circuit if circuit is not None else self.rng.choice(self.circuits)
        dag = c() if callable(c) else c
        self.original = dag
        dag = prepare(dag, self.cancel_merge)
        if t_react is None:
            t_react = self._loguniform(*self.t_react_range)
        if N is None:
            q0 = evaluate(dag, N=1e9, t_react=t_react, p=self.params)["Q"]
            N = q0 + self._loguniform(*self.spare_range)
        self.state = State(dag, N, t_react, self.score(dag, N, t_react))
        return self.state

    def score(self, dag: CircuitDAG, N=None, t_react=None) -> dict:
        s = self.state
        return evaluate(dag, N if N is not None else s.N,
                        t_react if t_react is not None else s.t_react, self.params)

    def actions(self) -> list[tuple[int, int]]:
        """Legal actions in the current state. Recompute every step: site ids
        are only valid for the DAG they were computed on."""
        dag = self.state.dag
        acts = [(i, s) for i, mv in enumerate(MOVES) for s in mv.sites(dag)]
        return acts + [STOP]

    def observe(self) -> Obs:
        """The current state as arrays (see encode.py). Valid until the next step."""
        s = self.state
        self._obs = encode(s.dag, s.cost, s.N, s.t_react, self.params, s.steps, self.max_steps)
        return self._obs

    def step_index(self, action) -> tuple[Obs, float, bool]:
        """Step with an action in array form: (row, move) from the mask of the
        last observe(), or None for STOP. Returns (next obs, reward, done)."""
        if action is None:
            _, r, done = self.step(STOP)
        else:
            row, move = action
            obs = self._obs
            if not obs.mask[row, move]:
                raise ValueError(f"illegal action: row {row}, move {obs.moves[move]}")
            _, r, done = self.step((int(move), int(obs.node_ids[row])))
        return self.observe(), r, done

    def lookahead(self, action) -> tuple[CircuitDAG, dict]:
        """Result of an action without committing to it."""
        if action == STOP:
            return self.state.dag, self.state.cost
        i, site = action
        dag = prepare(MOVES[i].apply(self.state.dag, site), self.cancel_merge)
        return dag, self.score(dag)

    def step(self, action) -> tuple[State, float, bool]:
        s = self.state
        if action == STOP:
            return self._finish(0.0)
        dag, cost = self.lookahead(action)
        reward = math.log(s.cost["C"]) - math.log(cost["C"])
        s.history.append((MOVES[action[0]].name, action[1], reward))
        s.dag, s.cost, s.steps = dag, cost, s.steps + 1
        done = s.steps >= self.max_steps or self.actions() == [STOP]
        if done:
            return self._finish(reward)
        return s, reward, False

    def _finish(self, reward: float):
        if self.verify_at_end:
            r = equivalent(self.original, self.state.dag)
            assert r, f"episode produced a wrong circuit: {r.reason}"
        return self.state, reward, True