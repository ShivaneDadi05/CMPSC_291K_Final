"""
How gates touch wires, when two gates commute, and walking a wire.

A gate touches each of its wires in one of three ways:
  "Z": diagonal on that wire in the computational basis (a control, the
       target of a phase gate, a Z measurement). It never changes the wire's
       classical value; at most it multiplies by a phase depending on it.
  "X": the target of an X gate, or an X measurement.
  "O": anything else (H, INIT, RELEASE). Treated as blocking.

Two gates commute if on every wire they share they touch it the same way and
that way is Z or X, and neither is conditioned on the other. This is a
sufficient condition, never a necessary one: when it says "commute" they do.
"""

from __future__ import annotations

from .dag import CircuitDAG, Node, cond_measurements


def touch(node: Node, w: int) -> str:
    """How `node` touches wire `w`: "Z", "X" or "O"."""
    if w in node.controls:
        return "Z"
    if w != node.target:
        raise ValueError(f"node does not touch wire {w}")
    if node.kind == "P":
        return "Z"
    if node.kind == "X":
        return "X"
    if node.kind == "M":
        return "Z" if node.basis == "Z" else "X"
    return "O"


def commutes(dag: CircuitDAG, u: int, v: int) -> bool:
    a, b = dag.nodes[u], dag.nodes[v]
    if v in cond_measurements(a.cond) or u in cond_measurements(b.cond):
        return False                      # a classical dependency between them
    for w in set(a.wires) & set(b.wires):
        ta, tb = touch(a, w), touch(b, w)
        if ta != tb or ta == "O":
            return False
    return True


def walk_z(dag: CircuitDAG, u: int, w: int, forward: bool = True):
    """Walk wire w from node u (exclusive), passing gates that are Z-type on w.
    Returns (passed, blocker): the node ids passed, and the first node that is
    not Z-type on w (None if the wire ends first). Every passed gate leaves
    w's classical value unchanged."""
    passed = []
    for nid in dag.walk(u, w, forward=forward):
        if touch(dag.nodes[nid], w) != "Z":
            return passed, nid
        passed.append(nid)
    return passed, None


def value_preserved(dag: CircuitDAG, u: int, v: int, w: int) -> bool:
    """Does wire w hold the same classical value just after u as just before v?
    True iff walking forward from u along w reaches v through Z-type gates only."""
    for nid in dag.walk(u, w):
        if nid == v:
            return True                   # reached v, whatever v does to w
        if touch(dag.nodes[nid], w) != "Z":
            return False
    return False                          # v is not after u on this wire
