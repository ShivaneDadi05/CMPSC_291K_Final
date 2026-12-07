"""
defines valid lookup table for the slide operation

What happens when a measurement on wire t slides back past the gate G just
before it. The identity behind every row: if G commutes with the measured
Pauli P_t, then G = Pi_+ (x) G_+ + Pi_- (x) G_-, and measuring first leaves
G_m on the other wires. Up to a per-branch sign (a global phase on that branch,
which equivalence allows), the rows are:

  gate before M on wire t            M_X                         M_Z
  X onto t with j controls           j=0: delete (a sign)        blocked
                                     j>=1: C^(j-1)Z on controls
  t is a control of X                blocked                     X without t
  P with t among its qubits          blocked                     j=0: delete; else P on the rest
  H on t                             delete H, relabel to M_Z    delete H, relabel to M_X
  anything else (INIT, ...)          blocked                     blocked

A replacement gate inherits G's condition and adds "this measurement gave 1".
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .dag import Node, cond_and


@dataclass
class Slide:
    action: str                  # "blocked", "delete", "relabel", "replace"
    basis: str = ""              # new basis, for "relabel"
    gate: Node | None = None     # new gate, for "replace" (no links yet)


def _phase_on(qubits: list[int], num: int, k: int, cond) -> Node:
    """A phase gate on a set of qubits (symmetric: any one can be the target)."""
    *ctrls, tgt = qubits
    return Node(kind="P", target=tgt, controls=tuple(ctrls), num=num, k=k, cond=cond)


def slide(g: Node, t: int, basis: str, m: int) -> Slide:
    """Result of sliding measurement m (basis `basis`, on wire t) past gate g."""
    if g.kind == "H":
        return Slide("relabel", basis="Z" if basis == "X" else "X")

    if g.kind == "X" and g.target == t:
        if basis != "X":
            return Slide("blocked")
        if not g.controls:
            return Slide("delete")
        return Slide("replace", gate=_phase_on(list(g.controls), 1, 0, cond_and(g.cond, m)))

    if g.kind == "X" and t in g.controls:
        if basis != "Z":
            return Slide("blocked")
        rest = tuple(c for c in g.controls if c != t)
        return Slide("replace", gate=replace(g, controls=rest, is_and=False,
                                             cond=cond_and(g.cond, m), prev={}, next={}))

    if g.kind == "P":
        if basis != "Z":
            return Slide("blocked")
        rest = [q for q in g.wires if q != t]
        if not rest:
            return Slide("delete")
        return Slide("replace", gate=_phase_on(rest, g.num, g.k, cond_and(g.cond, m)))

    return Slide("blocked")