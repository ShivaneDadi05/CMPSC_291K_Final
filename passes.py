"""Automatic passes: fixed parts of the environment's transition, not agent
choices. The environment runs them after every move.

insert_mx_at_clean_releases: every RELEASE marked clean becomes an X-basis
measurement. The wire is in |0>, so the measurement is unentangled, its outcome
is a fair coin, and nothing depends on it: the circuit is unchanged. It gives
the Slide move a measurement to slide. Idempotent, so it is safe to run after
every move (Share controls creates new clean releases).

Still to come here: cancel/merge to a fixpoint, including merging two identical
self-inverse gates into one with condition cond_xor(a, b).
"""

from __future__ import annotations

from .dag import CircuitDAG, Node


def insert_mx_at_clean_releases(dag: CircuitDAG) -> CircuitDAG:
    new = dag.copy()
    for nid, node in list(new.nodes.items()):
        if node.kind == "RELEASE" and node.clean:
            new.replace(nid, Node(kind="M", target=node.target, basis="X"))
    return new