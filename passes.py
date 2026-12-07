"""Automatic passes: fixed parts of the environment's transition, not agent
choices. The environment runs them after every move.

insert_mx_at_clean_releases: every RELEASE marked clean becomes an X-basis
measurement. The wire is in |0>, so the measurement is unentangled, its outcome
is a fair coin, and nothing depends on it: the circuit is unchanged. It gives
the Slide move a measurement to slide. Idempotent, so it is safe to run after
every move (Share controls creates new clean releases).

cancel_merge: remove or fuse pairs of gates, repeated until nothing changes.
A pair (u, v) qualifies when v is the first later gate of the same shape and
every gate between them, on every wire of u, commutes with u (commute.py), so
u can be moved next to v. Then:
  X, X    same target and controls: both removed. If conditioned, one X is
          kept at v with condition cond_xor(a, b) (X is self-inverse), removed
          if that condition is "never".
  P, P    same wires and same condition: angles add (numerators at a common
          k); removed if the sum is the identity. Different conditions: fused
          with cond_xor only when both are self-inverse (Z, CZ, CCZ).
  H, H    directly adjacent: both removed.
Also removed: a gate whose condition is "never", an identity phase, and an
ancilla wire that is only INIT followed by a release or an unread measurement.
The fused gate sits at v, after every measurement either condition reads.
Nodes on the phase-gradient register are never touched: kick back places new
additions relative to the earlier ones and relies on their X flips staying.
"""
from __future__ import annotations

from dataclasses import replace

from .commute import commutes
from .dag import CircuitDAG, Node, cond_measurements, cond_xor


def insert_mx_at_clean_releases(dag: CircuitDAG) -> CircuitDAG:
    new = dag.copy()
    for nid, node in list(new.nodes.items()):
        if node.kind == "RELEASE" and node.clean:
            new.replace(nid, Node(kind="M", target=node.target, basis="X"))
    return new


# ---------- cancel / merge ----------

def _signed(num: int, k: int) -> tuple[int, int]:
    """Phase (num, k) in lowest terms with num in (-2^k, 2^k]; (0, 0) = identity."""
    num %= 2 ** (k + 1)
    while k > 0 and num % 2 == 0:
        num //= 2
        k -= 1
    if num == 0:
        return 0, 0
    if num > 2 ** k:
        num -= 2 ** (k + 1)
    return num, k


def _self_inverse_phase(n: Node) -> bool:
    return _signed(n.num, n.k)[1] == 0


def _fuse(u: Node, v: Node):
    """What the pair becomes: "remove", a Node to put at v, or None (no rule)."""
    if u.kind == "X":
        if u.target != v.target or set(u.controls) != set(v.controls):
            return None
        if u.cond is None and v.cond is None:
            return "remove"
        if u.is_and or v.is_and:
            return None
        c = cond_xor(u.cond, v.cond)
        return "remove" if c == () else replace(v, cond=c, prev={}, next={})
    if u.kind == "P":
        if set(u.wires) != set(v.wires):
            return None
        if u.cond == v.cond:
            k = max(u.k, v.k)
            num, k = _signed(u.num * 2 ** (k - u.k) + v.num * 2 ** (k - v.k), k)
            return "remove" if (num, k) == (0, 0) else replace(v, num=num, k=k, prev={}, next={})
        if _self_inverse_phase(u) and _self_inverse_phase(v):
            c = cond_xor(u.cond, v.cond)
            return "remove" if c == () else replace(v, cond=c, prev={}, next={})
        return None
    return None


def _reaches(dag: CircuitDAG, u: int, v: int, w: int) -> bool:
    """Walking wire w forward from u reaches v past gates that commute with u."""
    for x in dag.walk(u, w):
        if x == v:
            return True
        if not commutes(dag, u, x):
            return False
    return False


def _partner(dag: CircuitDAG, u: int):
    """First later gate v that u can be fused with, and the result."""
    a = dag.nodes[u]
    for v in dag.walk(u, a.target):
        b = dag.nodes[v]
        if b.kind == a.kind and set(b.wires) == set(a.wires):
            out = _fuse(a, b)
            if out is not None and all(_reaches(dag, u, v, w) for w in a.wires):
                return v, out
        if not commutes(dag, u, v):
            return None
    return None


def _one_change(dag: CircuitDAG, protected: set[int]) -> bool:
    read = set()
    for n in dag.nodes.values():
        read |= cond_measurements(n.cond)
    for u in dag.topological_order():
        a = dag.nodes[u]
        if protected & set(a.wires):
            continue
        if a.cond == () or (a.kind == "P" and _signed(a.num, a.k) == (0, 0)):
            dag.remove(u)
            return True
        if a.kind == "H":
            v = a.next[a.target]
            if v is not None and dag.nodes[v].kind == "H":
                dag.remove(u)
                dag.remove(v)
                return True
        elif a.kind in ("X", "P"):
            hit = _partner(dag, u)
            if hit is not None:
                v, out = hit
                dag.remove(u)
                if out == "remove":
                    dag.remove(v)
                else:
                    dag.replace(v, out)
                return True
        elif a.kind == "INIT" and a.target not in dag.inputs:
            v = a.next[a.target]
            if v is not None:
                b = dag.nodes[v]
                if (b.kind == "RELEASE" and b.clean) or (b.kind == "M" and v not in read):
                    dag.remove(u)
                    dag.remove(v)
                    return True
    return False


def cancel_merge(dag: CircuitDAG) -> CircuitDAG:
    new = dag.copy()
    protected = set(new.meta["gradient"][1]) if "gradient" in new.meta else set()
    while _one_change(new, protected):
        pass
    return new