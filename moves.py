"""
Agent moves. Each move is a rewrite that provably preserves the circuit.

LowertoAnd, ShareControls, Slide, KickBack

Interface: sites(dag) lists node ids where the move is legal now (this is the
action mask); apply(dag, site) returns a new DAG and never edits its argument.
Moves do not run cleanup passes; the environment does that after each step.
Site ids are valid only for the DAG they were computed on.
"""

from __future__ import annotations

from dataclasses import replace

from . import slide_table
from .commute import touch, value_preserved, walk_z
from .dag import CircuitDAG, Node


class Move:
    name = "move"

    def sites(self, dag: CircuitDAG) -> list[int]:
        return [nid for nid in dag.nodes if self.legal(dag, nid)]

    def legal(self, dag: CircuitDAG, nid: int) -> bool:
        raise NotImplementedError

    def apply(self, dag: CircuitDAG, nid: int) -> CircuitDAG:
        if not self.legal(dag, nid):
            raise ValueError(f"{self.name}: not a legal site: {nid}")
        new = dag.copy()
        self._edit(new, nid)
        return new

    def _edit(self, dag: CircuitDAG, nid: int) -> None:
        raise NotImplementedError


class LowerToAnd(Move):
    """A Toffoli whose target is known to be |0> becomes a temporary AND
    (4 T instead of 7; Gidney 2018, building on Jones 2013).

    Legal when the node is an unconditioned doubly controlled X, not already
    an AND, and walking its target wire backwards passes only gates that are
    Z-type on that wire before reaching the wire's INIT. Z-type gates (controls,
    phases) leave |0> unchanged, so the target is still exactly |0>.
    The edit only sets the flag; the gates on the graph are unchanged."""
    name = "lower_to_and"

    def legal(self, dag: CircuitDAG, nid: int) -> bool:
        node = dag.nodes[nid]
        if node.kind != "X" or len(node.controls) != 2 or node.is_and or node.cond is not None:
            return False
        _, blocker = walk_z(dag, nid, node.target, forward=False)
        return blocker is not None and dag.nodes[blocker].kind == "INIT"

    def _edit(self, dag: CircuitDAG, nid: int) -> None:
        dag.replace(nid, replace(dag.nodes[nid], is_and=True))


class Slide(Move):
    """Slide a measurement back past the gate just before it on its wire.

    One move covers three constructions from the literature:
      - first slide of an inserted M_X past the uncompute Toffoli:
        measurement-based uncomputation (Gidney 2018; Jones 2013),
      - further slides of an M_X: measuring an ancilla early,
      - slides of an output qubit's final M_Z: measuring a control early
        (semiclassical QFT, Griffiths and Niu 1996; iterative phase estimation).
    The site is the measurement node. See slide_table.py for the rules."""
    name = "slide"

    def _rule(self, dag: CircuitDAG, nid: int):
        node = dag.nodes[nid]
        if node.kind != "M":
            return None
        prev = node.prev[node.target]
        if prev is None:
            return None
        r = slide_table.slide(dag.nodes[prev], node.target, node.basis, nid)
        return None if r.action == "blocked" else (prev, r)

    def legal(self, dag: CircuitDAG, nid: int) -> bool:
        return self._rule(dag, nid) is not None

    def _edit(self, dag: CircuitDAG, nid: int) -> None:
        prev, r = self._rule(dag, nid)
        if r.action == "delete":
            dag.remove(prev)
        elif r.action == "relabel":
            dag.remove(prev)
            dag.replace(nid, replace(dag.nodes[nid], basis=r.basis))
        else:                                  # "replace": the new gate keeps G's place
            dag.replace(prev, r.gate)          # on its other wires; t is dropped


class ShareControls(Move):
    """Two Toffolis with the same controls {x, y} and different targets a, b
    become: AND-able Toffoli x,y -> fresh t; CNOT t -> a; ...; CNOT t -> b;
    Toffoli x,y -> t; clean release of t. Standard identity (ancilla form of
    multiply-controlled gates, Barenco et al. 1995). 14 T -> 14 T as written;
    the saving comes from Lower to AND and Slide applied afterwards (-> 4 T),
    so this move is uphill on its own.

    The site is the first Toffoli u; its partner v is the next Toffoli on the
    same controls reachable along both control wires with their values
    unchanged. The compute into t is a plain Toffoli; lowering it is a
    separate move, so the moves stay independent."""
    name = "share_controls"

    @staticmethod
    def _is_toffoli(n: Node) -> bool:
        return n.kind == "X" and len(n.controls) == 2 and n.cond is None

    def partner(self, dag: CircuitDAG, u: int) -> int | None:
        g = dag.nodes[u]
        if not self._is_toffoli(g):
            return None
        x, y = g.controls
        for nid in dag.walk(u, x):
            h = dag.nodes[nid]
            if (self._is_toffoli(h) and set(h.controls) == {x, y}
                    and h.target != g.target and value_preserved(dag, u, nid, y)):
                return nid
            if touch(h, x) != "Z":
                return None
        return None

    def legal(self, dag: CircuitDAG, nid: int) -> bool:
        return self.partner(dag, nid) is not None

    def _edit(self, dag: CircuitDAG, u: int) -> None:
        v = self.partner(dag, u)
        x, y = dag.nodes[u].controls
        a, b = dag.nodes[u].target, dag.nodes[v].target
        t = dag.new_wire()
        init = dag.insert(Node(kind="INIT", target=t), after={t: None})
        up = dag.nodes[u].prev
        comp = dag.insert(Node(kind="X", target=t, controls=(x, y)),
                          after={x: up[x], y: up[y], t: init})
        prev_a = dag.nodes[u].prev[a]
        dag.remove(u)
        cn_a = dag.insert(Node(kind="X", target=a, controls=(t,)), after={a: prev_a, t: comp})
        vp = dict(dag.nodes[v].prev)
        dag.remove(v)
        cn_b = dag.insert(Node(kind="X", target=b, controls=(t,)), after={b: vp[b], t: cn_a})
        unc = dag.insert(Node(kind="X", target=t, controls=(x, y)),
                         after={x: vp[x], y: vp[y], t: cn_b})
        dag.insert(Node(kind="RELEASE", target=t, clean=True), after={t: unc})


class KickBack(Move):
    pass

MOVES: list[Move] = [LowerToAnd(), Slide(), ShareControls()]