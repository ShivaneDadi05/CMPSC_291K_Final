"""Benchmark tasks with reference returns, for judging a trained policy.

A task is a starting circuit and a machine (N, t_react). For each task:
  greedy      return of the greedy policy (simulated in the environment)
  literature  return of each published construction, built in our DAG and
              scored by the same cost model (never numbers copied from papers)
  best_known  the largest return we know how to reach with the move set:
              exhaustive search where it finishes, otherwise the best of
              greedy, the literature circuits, and (coherent QFT) a scan over
              every per-layer kick back choice
Return = log(C_start / C_end), the same quantity an episode's rewards sum to.

A policy's score on a task: (ret - greedy) / (best_known - greedy) where the
gap is positive; on tasks with no gap, greedy is already optimal.

Literature constructions (see literature()):
  adder          Gidney 2018 (temporary AND, measured uncompute)
  measured QFT   Griffiths-Niu 1996 semiclassical QFT (measure every control early)
  coherent QFT   direct synthesis; phase-gradient kick back on every layer
                 (Nam, Su, Maslov 2020), in two forms: "fast" (AND per addend
                 bit) and "mid" (Gidney's controlled adder). These are our
                 exact-QFT renditions; the paper also truncates small rotations.
  fanout         none published for this synthetic circuit
  lookup         unary iteration without an outer control (Babbush et al. 2018)
"""
from __future__ import annotations

import itertools
import json
import math

from .baselines import canonical_key, greedy_policy, run_episode
from .circuits import fanout, gidney_adder, lookup, qft, textbook_adder, unary_lookup
from .cost import Params, analyse, code_distance
from .env import CompilerEnv, prepare
from .moves import MOVES, KickBack, LowerToAnd, ShareControls, Slide

SPARES = (4, 16, 40, 100, 400)          # N = Q_start + spare
T_REACT = (0.8,)

CIRCUITS = {                             # name: (family, size, held out from training?)
    "adder3": ("adder", 3, False), "adder4": ("adder", 4, False), "adder5": ("adder", 5, False),
    "adder6": ("adder", 6, True),
    "fanout3": ("fanout", 3, False), "fanout4": ("fanout", 4, False), "fanout5": ("fanout", 5, True),
    "mqft3": ("mqft", 3, False), "mqft4": ("mqft", 4, False), "mqft5": ("mqft", 5, False),
    "mqft6": ("mqft", 6, True),
    "qft4": ("qft", 4, False), "qft5": ("qft", 5, False), "qft6": ("qft", 6, False),
    "qft8": ("qft", 8, True),
    # evaluation only: a family no policy is trained on (size = word width)
    "lookup4": ("lookup", 4, True), "lookup6": ("lookup", 6, True), "lookup8": ("lookup", 8, True),
}


def make(name: str):
    family, n, _ = CIRCUITS[name]
    return {"adder": lambda: textbook_adder(n), "fanout": lambda: fanout(n),
            "mqft": lambda: qft(n, swaps=False, measure=True),
            "lookup": lambda: lookup(n),
            "qft": lambda: qft(n, swaps=False)}[family]


def _kick(dag, choice):
    for q, a in enumerate(choice):
        if a != "none":
            kb = KickBack(a)
            dag = kb.apply(dag, [s for s in kb.sites(dag) if dag.nodes[s].target == q][0])
    return prepare(dag)


def _exhaust(dag, move, trail=None):
    """Apply one move until it has no site left; optionally record each circuit."""
    while move.sites(dag):
        dag = prepare(move.apply(dag, move.sites(dag)[0]))
        if trail is not None:
            trail.append(dag)
    return dag


def _lookup_entry(dag, nid) -> int:
    """Which table entry a Toffoli on the address belongs to: entries are
    separated by an X gate on address wire 1."""
    flips = 0
    for m in dag.wire_nodes(1):
        if m == nid:
            return flips - 1
        node = dag.nodes[m]
        if node.kind == "X" and node.target == 1 and not node.controls:
            flips += 1
    raise ValueError(nid)


def _lookup_candidates(n: int) -> list:
    """For every subset of the four entries: share controls fully inside those
    entries, then lower every AND, then slide every measurement, keeping each
    circuit on the way."""
    out, sh = [], ShareControls()
    for mask in itertools.product((False, True), repeat=4):
        dag = prepare(lookup(n))
        while True:
            sites = [s for s in sh.sites(dag) if mask[_lookup_entry(dag, s)]]
            if not sites:
                break
            sites.sort(key=lambda s_: sh._mode(dag, s_)[0] != "extend")   # grow a register before opening a new one
            dag = prepare(sh.apply(dag, sites[0]))
        trail = [dag]
        dag = _exhaust(dag, LowerToAnd(), trail)
        _exhaust(dag, Slide(), trail)
        out += trail
    return out


def literature(name: str) -> dict:
    """Published constructions for this circuit, as DAGs in our representation."""
    family, n, _ = CIRCUITS[name]
    if family == "adder":
        return {"Gidney 2018": prepare(gidney_adder(n))}
    if family == "mqft":
        d, sl = prepare(qft(n, swaps=False, measure=True)), Slide()
        while sl.sites(d):
            d = prepare(sl.apply(d, sl.sites(d)[0]))
        return {"Griffiths-Niu 1996": d}
    if family == "qft":
        base = qft(n, swaps=False)
        return {"direct synthesis": prepare(base),
                "kick back all layers (fast)": _kick(base, ("fast",) * (n - 1)),
                "kick back all layers (mid)": _kick(base, ("mid",) * (n - 1))}
    if family == "lookup":
        return {"Babbush 2018 (unary iteration)":
                _exhaust(_exhaust(prepare(unary_lookup(n)), LowerToAnd()), Slide())}
    return {}


def cost_from(a: dict, N: float, t_react: float, p: Params = Params()) -> float:
    """C from analyse() output; inf if the circuit does not fit."""
    if N <= a["Q"]:
        return math.inf
    L = max(a["V"] / (N - a["Q"]), t_react * a["D"])
    S = L * a["Q"] + a["V"]
    return S * code_distance(S, p) ** 3


def reachable(start, max_states: int = 20_000):
    """Every circuit reachable by legal moves (machine-independent).
    Returns (list of DAGs, complete?)."""
    start = prepare(start)
    seen, frontier, out = {canonical_key(start)}, [start], [start]
    while frontier and len(seen) < max_states:
        dag = frontier.pop()
        for mv in MOVES:
            for s in mv.sites(dag):
                new = prepare(mv.apply(dag, s))
                key = canonical_key(new)
                if key not in seen:
                    seen.add(key)
                    frontier.append(new)
                    out.append(new)
    return out, not frontier


def candidates(name: str, max_states: int = 20_000):
    """Circuits to take the best over, and how complete the set is."""
    family, n, _ = CIRCUITS[name]
    if family == "qft":                  # every per-layer choice; last layer (one rotation) too
        base = qft(n, swaps=False)
        return [_kick(base, ch) for ch in itertools.product(("none", "fast", "mid"), repeat=n - 1)], \
            "scan of per-layer kick back choices"
    if family == "lookup":
        return _lookup_candidates(n), "scan of per-entry share choices, then AND and slides"
    dags, complete = reachable(make(name)(), max_states)
    return dags, "exhaustive" if complete else f"partial search ({len(dags)} circuits)"


def build(names=None, spares=SPARES, t_reacts=T_REACT, max_states: int = 20_000, log=print) -> list[dict]:
    tasks = []
    for name in names or CIRCUITS:
        family, n, held_out = CIRCUITS[name]
        mk = make(name)
        start = prepare(mk())
        lit = literature(name)
        cands, how = candidates(name, max_states)
        env = CompilerEnv([mk], seed=0)
        for tr in t_reacts:
            a0 = analyse(start, tr)
            a_lit = {k: analyse(d, tr) for k, d in lit.items()}
            a_c = [analyse(d, tr) for d in cands]
            for spare in spares:
                N = a0["Q"] + spare
                c0 = cost_from(a0, N, tr)
                ret = lambda a: math.log(c0 / cost_from(a, N, tr)) if cost_from(a, N, tr) < math.inf else None
                g = run_episode(env, greedy_policy(), circuit=mk, N=N, t_react=tr)["ret"]
                lits = {k: ret(a) for k, a in a_lit.items()}
                pool = [g, 0.0] + [r for r in map(ret, a_c) if r is not None]
                if family != "lookup":       # unary iteration is not reachable with the move set
                    pool += [r for r in lits.values() if r is not None]
                tasks.append(dict(circuit=name, family=family, n=n, held_out=held_out, N=N, spare=spare,
                                  t_react=tr, C_start=c0, greedy=g, literature=lits,
                                  best_known=max(pool), best_known_from=how))
        log(f"{name}: {len(cands)} candidate circuits ({how})")
    return tasks


def score(task: dict, ret: float) -> float | None:
    """Fraction of the greedy-to-best gap a return closes; None if no gap."""
    gap = task["best_known"] - task["greedy"]
    return None if gap < 1e-6 else (ret - task["greedy"]) / gap


if __name__ == "__main__":
    import sys
    tasks = build(sys.argv[2:] or None)
    with open(sys.argv[1] if len(sys.argv) > 1 else "benchmark.json", "w") as f:
        json.dump(tasks, f, indent=1)