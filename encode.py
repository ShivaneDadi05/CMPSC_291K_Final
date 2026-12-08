"""
Turn the environment state into plain arrays for a graph network.

We're using GNNs instead of a standard MLP so the agent training can be generalized across circuits

Everything here is numpy; no torch dependency. One Obs is valid for one step:
rows are nodes in topological order and change after every move.

Obs fields
----------
node_ids   int[n]        row -> node id in the DAG (for debugging; the agent
                         never needs it, env.step_index maps rows back)
node_kind  int[n]        index into dag.KINDS: X, P, H, INIT, M, RELEASE
node_feat  float[n, F]   see NODE_FEATURES
edges      int[e, 2]     (source row, destination row), one per wire link
edge_type  int[e]        0..3 = 2*(source is the target on that wire)
                                 + (destination is the target on that wire);
                         "not the target" means a control
cond_edges int[c, 2]     (measurement row, conditioned gate row)
context    float[G]      see CONTEXT_FEATURES
mask       bool[n, M]    mask[row, move] = that move is legal at that node
partner    int[n, M]     row of a gate related to each action (self if none)
relation   float[n, M, 3] partner present, row distance / n, share-extend flag
moves      tuple[str]    move names, in mask column order

Action: (row, move) with mask[row, move] true, or None for STOP (always legal).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .cost import gate_cost, reduced_phase
from .dag import KINDS, CircuitDAG, cond_measurements
from .moves import MOVES

NODE_FEATURES = (
    "n_controls",        # 0, 1, 2, ...
    "is_and",            # temporary AND (target known |0>)
    "basis_x",           # M in the X basis
    "basis_z",           # M in the Z basis
    "conditioned",       # has a classical condition
    "n_cond_meas",       # how many measurements the condition reads
    "phase_k",           # reduced k of a phase gate (0 for Z/CZ, 1 for S, 2 for T, ...)
    "phase_negative",    # phase gate with a negative angle
    "is_pauli_phase",    # phase gate with reduced k = 0 (Z, CZ, CCZ)
    "target_is_input",   # target wire is a data wire
    "on_register",       # touches the phase-gradient register
    "n_T",               # T count of this gate under the cost model
    "log_vol",           # log(1 + volume of this gate)
    "depth",             # reaction depth of this gate
    "position",          # row / n: where the node sits in topological order
)
CONTEXT_FEATURES = (
    "log_spare",         # log(max(N - Q, min_spare))
    "log_t_react",
    "log_N",
    "log_V",
    "log_Q",
    "log_D",             # log(1 + D)
    "reaction_bound",    # 1 if t_react*D sets the runtime, 0 if V/(N-Q) does
    "d",                 # code distance
    "log_C",
    "progress",          # steps taken / max_steps
)


@dataclass
class Obs:
    node_ids: np.ndarray
    node_kind: np.ndarray
    node_feat: np.ndarray
    edges: np.ndarray
    edge_type: np.ndarray
    cond_edges: np.ndarray
    context: np.ndarray
    mask: np.ndarray
    moves: tuple
    partner: np.ndarray
    relation: np.ndarray

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    def legal_actions(self) -> list[tuple[int, int]]:
        """All legal (row, move) pairs. STOP (None) is legal in addition."""
        return [(int(r), int(m)) for r, m in zip(*np.nonzero(self.mask))]


def encode(dag: CircuitDAG, cost: dict, N: float, t_react: float, params,
           steps: int = 0, max_steps: int = 1) -> Obs:
    order = dag.topological_order()
    row = {nid: i for i, nid in enumerate(order)}
    n = len(order)
    reg = set(dag.meta["gradient"][1]) if "gradient" in dag.meta else set()
    inputs = set(dag.inputs)

    kind = np.zeros(n, dtype=np.int64)
    feat = np.zeros((n, len(NODE_FEATURES)), dtype=np.float32)
    edges, etype, cedges = [], [], []
    for i, nid in enumerate(order):
        nd = dag.nodes[nid]
        kind[i] = KINDS.index(nd.kind)
        g = gate_cost(nd, params, t_react)
        k = reduced_phase(nd)[1] if nd.kind == "P" else 0
        feat[i] = (
            len(nd.controls), nd.is_and,
            nd.kind == "M" and nd.basis == "X", nd.kind == "M" and nd.basis == "Z",
            nd.cond is not None, len(cond_measurements(nd.cond)),
            k, nd.kind == "P" and nd.num < 0, nd.kind == "P" and k == 0,
            nd.target in inputs, bool(reg & set(nd.wires)),
            g.n_T, math.log1p(g.vol), g.depth, i / max(n, 1),
        )
        for w in nd.wires:
            nx = nd.next[w]
            if nx is not None:
                edges.append((i, row[nx]))
                etype.append(2 * (w == nd.target) + (w == dag.nodes[nx].target))
        for m in sorted(cond_measurements(nd.cond)):
            cedges.append((row[m], i))

    mask = np.zeros((n, len(MOVES)), dtype=bool)
    partner = np.broadcast_to(np.arange(n, dtype=np.int64)[:, None], (n, len(MOVES))).copy()
    relation = np.zeros((n, len(MOVES), 3), dtype=np.float32)
    for j, mv in enumerate(MOVES):
        for s in mv.sites(dag):
            i = row[s]
            mask[i, j] = True
            related, extend = None, False
            if mv.name == "slide":
                nd = dag.nodes[s]
                related = nd.prev[nd.target]
            elif mv.name == "share_controls":
                mode, related = mv._mode(dag, s)
                extend = mode == "extend"
            elif mv.name.startswith("kick_back"):
                nd = dag.nodes[s]
                related = nd.next[nd.target]
            if related is not None:
                partner[i, j] = row[related]
                relation[i, j] = (1.0, abs(row[related] - i) / max(n, 1), float(extend))

    spare = max(N - cost["Q"], params.min_spare)
    context = np.array([
        math.log(spare), math.log(t_react), math.log(N), math.log(max(cost["V"], 1.0)),
        math.log(max(cost["Q"], 1)), math.log1p(cost["D"]),
        cost["binding"] == "reaction", cost["d"], math.log(cost["C"]),
        steps / max(max_steps, 1),
    ], dtype=np.float32)

    as2 = lambda x: np.array(x, dtype=np.int64).reshape(-1, 2)
    return Obs(np.array(order, dtype=np.int64), kind, feat, as2(edges),
               np.array(etype, dtype=np.int64), as2(cedges), context, mask,
               tuple(mv.name for mv in MOVES), partner, relation)
