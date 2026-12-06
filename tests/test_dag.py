"""
Entirely claude-generated
"""

from ..dag import CircuitDAG, Node

# x=0, y=1, s=2 are inputs; t=3 is an ancilla.
GATES = [
    dict(kind="INIT", target=3),
    dict(kind="X", target=3, controls=(0, 1)),   # Toffoli x,y -> t
    dict(kind="X", target=2, controls=(3,)),     # CNOT t -> s
    dict(kind="X", target=3, controls=(0, 1)),   # Toffoli x,y -> t
    dict(kind="RELEASE", target=3, clean=True),
]


def build():
    dag = CircuitDAG.from_gates(GATES, n_inputs=3)
    dag.validate()
    return dag


def test_round_trip():
    dag = build()
    out = dag.to_gates()
    assert [(g["kind"], g["target"], g["controls"]) for g in out] == \
           [(g["kind"], g["target"], g.get("controls", ())) for g in GATES]


def test_wire_chains():
    dag = build()
    kinds = [dag.nodes[n].kind for n in dag.wire_nodes(3)]
    assert kinds == ["INIT", "X", "X", "X", "RELEASE"]
    assert [dag.nodes[n].kind for n in dag.wire_nodes(0)] == ["X", "X"]


def test_measure_away_edit():
    """The edit the slide move will make: replace the second Toffoli by an
    X measurement on t and a CZ on x,y conditioned on it."""
    dag = build()
    tof2 = dag.wire_nodes(3)[3]
    release = dag.wire_nodes(3)[4]
    anchor_x, anchor_y = dag.nodes[tof2].prev[0], dag.nodes[tof2].prev[1]
    m = dag.replace(tof2, Node(kind="M", target=3, basis="X"))
    dag.remove(release)
    dag.insert(Node(kind="P", target=1, controls=(0,), k=0, cond=m),
               after={0: anchor_x, 1: anchor_y})
    dag.validate()
    kinds = [g["kind"] for g in dag.to_gates()]
    assert kinds.index("M") < kinds.index("P")      # fixup after its measurement


def test_copy_is_independent():
    dag = build()
    c = dag.copy()
    c.remove(c.wire_nodes(3)[2])
    c.validate()
    dag.validate()
    assert len(dag.nodes) == len(c.nodes) + 1