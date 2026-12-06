"""
Entirely claude-generated
"""

import time

from ..circuits import P, X, H, M, INIT, RELEASE, to_dag, textbook_adder, adder_wires
from ..commute import commutes, touch, value_preserved, walk_z


def test_touch_types():
    dag = to_dag([X(2, 0, 1), P(0, 1, 2), H(1), M(2, "X")], n_inputs=3)
    tof, t, h, m = dag.topological_order()
    assert touch(dag.nodes[tof], 0) == "Z" and touch(dag.nodes[tof], 2) == "X"
    assert touch(dag.nodes[t], 0) == "Z"
    assert touch(dag.nodes[h], 1) == "O"
    assert touch(dag.nodes[m], 2) == "X"


def test_commutation_rule():
    # CNOT(0->1) then CNOT(0->2): shared control -> commute
    d = to_dag([X(1, 0), X(2, 0)], 3); a, b = d.topological_order()
    assert commutes(d, a, b)
    # CNOT(0->1) then CNOT(1->2): target of one is control of the other
    d = to_dag([X(1, 0), X(2, 1)], 3); a, b = d.topological_order()
    assert not commutes(d, a, b)
    # two CNOTs onto the same target commute
    d = to_dag([X(2, 0), X(2, 1)], 3); a, b = d.topological_order()
    assert commutes(d, a, b)
    # T on a wire and a CNOT controlled by it commute
    d = to_dag([P(0, 1, 2), X(1, 0)], 2); a, b = d.topological_order()
    assert commutes(d, a, b)
    # H blocks
    d = to_dag([H(0), X(1, 0)], 2); a, b = d.topological_order()
    assert not commutes(d, a, b)
    # a gate conditioned on a measurement never commutes with it
    d = to_dag([M(0, "Z"), P(1, 1, 0, cond=0)], 2); a, b = d.topological_order()
    assert not commutes(d, a, b)


def test_value_preserved_passes_controls_and_phases():
    # x = 0, y = 1, a = 2, b = 3, s = 4
    gates = [X(2, 0, 1), X(4, 0), P(0, 1, 2), X(3, 0, 1)]
    d = to_dag(gates, 5)
    t1, cn, tg, t2 = d.topological_order()
    assert value_preserved(d, t1, t2, 0)          # x only used as control / phase
    assert value_preserved(d, t1, t2, 1)


def test_value_preserved_blocked_by_flip():
    gates = [X(2, 0, 1), X(0), X(3, 0, 1)]        # X on x in between
    d = to_dag(gates, 4)
    t1, flip, t2 = d.topological_order()
    assert not value_preserved(d, t1, t2, 0)
    assert value_preserved(d, t1, t2, 1)


def test_walk_back_from_carry_toffoli_reaches_init():
    """Precondition shape for Lower to AND, on the real adder."""
    n = 4
    dag = textbook_adder(n)
    _, _, c = adder_wires(n)
    for i in range(1, n):
        first = dag.wire_nodes(c[i])[1]           # compute Toffoli onto c_i
        passed, blocker = walk_z(dag, first, c[i], forward=False)
        assert dag.nodes[blocker].kind == "INIT"


def test_fast_copy_is_independent_and_faster():
    import copy
    dag = textbook_adder(8)
    c = dag.copy()
    c.remove(c.wire_nodes(c.inputs[0])[0])
    c.validate(); dag.validate()
    assert len(dag.nodes) == len(c.nodes) + 1
    t0 = time.perf_counter(); [dag.copy() for _ in range(200)]; fast = time.perf_counter() - t0
    t0 = time.perf_counter(); [copy.deepcopy(dag) for _ in range(200)]; slow = time.perf_counter() - t0
    assert fast < slow