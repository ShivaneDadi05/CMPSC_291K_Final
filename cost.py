"""
Cost model: estimated fault-tolerant spacetime volume of a circuit DAG.

FLASQ cost model: Huggins, Khattar, Xu, Harrigan, Kang, Low, Fowler, Rubin,
Babbush, arXiv:2511.08508 (2025, preprint). Volumes are in blocks (one surface
code patch for d cycles). Per-gate volumes are FLASQ's *conservative* entries
(Table I, Table IV):

    Pauli                      0          (software)
    X/Z measurement or init    0
    H                          7
    S                          5.5
    CNOT, CZ                   5 p        p = Manhattan distance; no layout here, p = Params.p
    T                          1.5 v_cult + t_react + 6                      depth 1
    AND (temporary)            4 v_cult + 2 t_react + 5 p + 64              depth 1
    Toffoli                    4 v_cult + 5 t_react + 5 p + 68              depth 2
    AND-dagger                 = CZ  (measurement + fixup: our Slide produces exactly this)
    R_Z(theta)                 n_rot (2 + Vol(T)) + 2 Vol(S) + 2 Vol(H) + 2 Vol(CNOT) + 10
                               n_rot = 0.53 log2(1/eps_rot) + 4.86 (mixed fallback synthesis)

Not in FLASQ, derived here (stated as ours in the report):
    controlled phase P(theta) = 3 half-angle phases + 2 CNOTs (standard decomposition)
    CCZ = Toffoli volume + 2 H; controlled-controlled phase: rough, two Toffolis + one
    controlled phase.

Runtime and volume (FLASQ):
    L = max(V / (N - Q), t_react * D),   S = L Q + V,   in logical timesteps / blocks.
Code distance (FLASQ): logical error per patch per cycle c_cyc Lambda^(-(d+1)/2),
c_cyc = 0.03, Lambda = 0.01 / p_phys; d is the smallest (smooth) d with
c_cyc Lambda^(-(d+1)/2) d S <= eps. Physical cost C = S d^3 (block = d^3 units).

Remaining assumptions (one place: Params):
    v_cult = 3 blocks: the fixed value FLASQ uses in its Appendix C comparison;
             its real value depends on p_phys and target error (FLASQ Fig. 10).
    p = 1: unit routing distance, since we model no layout.
    t_react in logical timesteps: 10 us reaction, 1 us cycles, d ~ 13 gives ~0.8.

Reaction depth D. FLASQ's D is the longest path in the gate graph (edges =
shared qubits), each gate weighted by its measurement depth: an upper bound.
d_mode="flasq" computes exactly that. d_mode="commute" (default) is tighter:
an outcome's correction only delays later gates that do not commute with it,
and Pauli fixups never delay anything. See README notes in the report.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .commute import touch
from .dag import CircuitDAG, Node, cond_measurements


@dataclass(frozen=True)
class Params:
    v_cult: float = 3.0
    p: float = 1.0
    eps_rot: float = 1e-3
    p_phys: float = 1e-3
    c_cyc: float = 0.03
    p_th: float = 1e-2
    eps: float = 1e-2
    min_spare: float = 0.25

    @property
    def Lambda(self) -> float:
        return self.p_th / self.p_phys

    @property
    def n_rot(self) -> float:
        return 0.53 * math.log2(1 / self.eps_rot) + 4.86


@dataclass(frozen=True)
class GateCost:
    n_T: float          # T-equivalent count (for reporting)
    vol: float          # ancilla volume in blocks
    depth: float        # measurement depth (reaction steps it adds)


def reduced_phase(node: Node) -> tuple[int, int]:
    """(num, k) in lowest terms, num taken mod 2^(k+1); (0, 0) is the identity."""
    num, k = node.num, node.k
    while k > 0 and num % 2 == 0:
        num //= 2
        k -= 1
    num %= 2 ** (k + 1)
    if num == 0:
        return 0, 0
    return num, k


def _vols(p: Params, t_react: float):
    H, S, CX = 7.0, 5.5, 5.0 * p.p
    T = 1.5 * p.v_cult + t_react + 6.0
    ROT = p.n_rot * (2 + T) + 2 * S + 2 * H + 2 * CX + 10
    AND = 4 * p.v_cult + 2 * t_react + 5 * p.p + 64
    TOF = 4 * p.v_cult + 5 * t_react + 5 * p.p + 68
    return H, S, CX, T, ROT, AND, TOF


def _phase(k: int, p: Params, t_react: float) -> GateCost:
    """Uncontrolled phase exp(i pi num / 2^k) with num odd."""
    H, S, CX, T, ROT, AND, TOF = _vols(p, t_react)
    if k == 0:
        return GateCost(0, 0.0, 0)          # Z: Pauli
    if k == 1:
        return GateCost(0, S, 0)
    if k == 2:
        return GateCost(1, T, 1)
    return GateCost(p.n_rot, ROT, p.n_rot)


def gate_cost(node: Node, p: Params = Params(), t_react: float = 1.0) -> GateCost:
    H, S, CX, T, ROT, AND, TOF = _vols(p, t_react)
    c = len(node.controls)
    if node.kind in ("INIT", "M", "RELEASE"):
        return GateCost(0, 0.0, 0)
    if node.kind == "H":
        return GateCost(0, H, 0)
    if node.kind == "X":
        if c == 0:
            return GateCost(0, 0.0, 0)
        if c == 1:
            return GateCost(0, CX, 0)
        if c == 2:
            return GateCost(4, AND, 1) if node.is_and else GateCost(4, TOF, 2)
        return GateCost(4 * (2 * c - 3), (2 * c - 3) * TOF, 2 * (c - 1))   # ladder, rough
    num, k = reduced_phase(node)
    if (num, k) == (0, 0):
        return GateCost(0, 0.0, 0)
    if c == 0:
        return _phase(k, p, t_react)
    if c == 1:
        if k == 0:
            return GateCost(0, CX, 0)                     # CZ
        half = _phase(k + 1, p, t_react)                  # 3 half-angle phases + 2 CNOTs
        return GateCost(3 * half.n_T, 3 * half.vol + 2 * CX, 2 * half.depth)
    if c == 2 and k == 0:
        return GateCost(4, TOF + 2 * H, 2)                # CCZ
    inner = gate_cost(Node(kind="P", target=node.target, controls=(0,), num=num, k=k), p, t_react)
    return GateCost(8 + inner.n_T, 2 * TOF + inner.vol, 4 + inner.depth)   # rough


def is_pauli(node: Node) -> bool:
    if node.controls:
        return False
    if node.kind == "X":
        return True
    return node.kind == "P" and reduced_phase(node)[1] == 0


def dependencies(dag: CircuitDAG, nid: int, mode: str = "commute") -> set[int]:
    """Predecessors that nid must wait for. "flasq": the previous gate on every
    wire. "commute": the nearest earlier gate on each wire that does not commute
    with nid there. Plus, in both modes, the measurements nid is conditioned on."""
    node = dag.nodes[nid]
    deps = set(cond_measurements(node.cond))
    for w in node.wires:
        if mode == "flasq":
            if node.prev[w] is not None:
                deps.add(node.prev[w])
            continue
        mine = touch(node, w)
        for u in dag.walk(nid, w, forward=False):
            theirs = touch(dag.nodes[u], w)
            if mine == "O" or theirs != mine:
                deps.add(u)
                break
    return deps


def analyse(dag: CircuitDAG, t_react: float, p: Params = Params(),
            d_mode: str = "commute") -> dict:
    """Machine-independent quantities: V, n_T, D, Q."""
    order = dag.topological_order()
    deps = {nid: dependencies(dag, nid, d_mode) for nid in order}
    e: dict[int, float] = {}
    pend: dict[int, float] = {}
    layer: dict[int, int] = {}
    V, n_T, D = 0.0, 0.0, 0.0
    for nid in order:
        node = dag.nodes[nid]
        g = gate_cost(node, p, t_react)
        n_T += g.n_T
        V += g.vol
        ds = deps[nid]
        cond_ms = cond_measurements(node.cond)
        wire_deps = ds - cond_ms
        e_in = max((e[u] for u in ds), default=0)
        p_in = max((pend[u] for u in wire_deps), default=0)
        p_cond = max((pend[m] for m in cond_ms), default=0)
        if d_mode == "flasq":
            e[nid] = max(e_in, max((pend[u] for u in ds), default=0))
            pend[nid] = e[nid] + g.depth
        elif g.depth > 0 or node.kind == "M":
            e[nid] = max(e_in, p_in, p_cond)
            pend[nid] = e[nid] + max(g.depth, 1 if node.kind == "M" else 0)
        else:
            e[nid] = e_in
            pend[nid] = p_in if (not cond_ms or is_pauli(node)) else max(p_in, p_cond)
        layer[nid] = 1 + max((layer[u] for u in ds), default=0)
        D = max(D, e[nid] + g.depth)       # a measurement adds depth only via what waits on it

    # peak live qubits: ancillas allocated at first use, freed at last use
    last = max(layer.values(), default=0)
    events: dict[int, int] = {}
    for w in dag.head:
        ids = [n for n in dag.wire_nodes(w) if dag.nodes[n].kind != "INIT"]
        if not ids and w not in dag.inputs:
            continue
        # an ancilla is allocated at its first gate that touches another wire:
        # single-qubit preparation (H, phases) can be done just in time, so it
        # does not hold the qubit from time 0 (matters for the gradient register)
        joint = [n for n in ids if len(dag.nodes[n].wires) > 1]
        start = 0 if w in dag.inputs else min(layer[n] for n in (joint or ids))
        ended = ids and dag.nodes[ids[-1]].kind in ("M", "RELEASE")
        end = max(layer[n] for n in ids) if ended else last
        events[start] = events.get(start, 0) + 1
        events[end + 1] = events.get(end + 1, 0) - 1
    Q, live = 0, 0
    for tstep in sorted(events):
        live += events[tstep]
        Q = max(Q, live)
    return dict(V=V, n_T=n_T, D=D, Q=Q)


def code_distance(S: float, p: Params) -> float:
    """Smallest (real-valued) d with c_cyc Lambda^(-(d+1)/2) d S <= eps."""
    d = 3.0
    for _ in range(20):
        d = max(3.0, 2.0 * math.log(p.c_cyc * d * max(S, 1.0) / p.eps) / math.log(p.Lambda) - 1.0)
    return d


def evaluate(dag: CircuitDAG, N: float, t_react: float, p: Params = Params(),
             d_mode: str = "commute") -> dict:
    """Full cost for a machine with N logical qubits and reaction time t_react
    (in logical timesteps)."""
    a = analyse(dag, t_react, p, d_mode)
    spare = max(N - a["Q"], p.min_spare)
    L_space = a["V"] / spare
    L_react = t_react * a["D"]
    L = max(L_space, L_react)
    S = L * a["Q"] + a["V"]
    d = code_distance(S, p)
    return dict(**a, L=L, S=S, d=d, C=S * d ** 3, feasible=N > a["Q"],
                binding="reaction" if L_react >= L_space else "space")