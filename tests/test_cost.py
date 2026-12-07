import pytest

from ..circuits import H, M, P, X, gidney_adder, qft, textbook_adder, to_dag
from ..cost import Params, analyse, evaluate, gate_cost
from ..dag import Node
from ..moves import LowerToAnd, ShareControls, Slide
from ..passes import insert_mx_at_clean_releases

T = (1, 2)


def D(gates, n):
    return analyse(to_dag(gates, n), t_react=1.0)["D"]


def test_flasq_depth_is_an_upper_bound():
    for gates, n in [([P(0, *T), P(0, *T)], 1), ([P(0, *T), H(0), P(0, *T)], 1)]:
        dag = to_dag(gates, n)
        assert analyse(dag, 1.0, d_mode="flasq")["D"] >= analyse(dag, 1.0)["D"]
    for n in (3, 5):
        for dag in (textbook_adder(n), gidney_adder(n)):
            assert analyse(dag, 1.0, d_mode="flasq")["D"] >= analyse(dag, 1.0)["D"]


def test_reaction_depth_hand_cases():
    assert D([P(0, *T)], 1) == 1
    assert D([P(0, *T), P(0, *T)], 1) == 1              # commute: no wait
    assert D([P(0, *T), H(0), P(0, *T)], 1) == 2        # H between: wait
    assert D([P(0, *T), P(1, *T)], 2) == 1              # different wires: parallel
    assert D([H(0), X(1, 0)], 2) == 0                   # Clifford only


def test_pauli_fixup_never_waits_but_clifford_fixup_can():
    # measure q1; conditioned gate on q0; then H and a T on q0
    pauli = [M(1, "Z"), P(0, 1, 0, cond=0), H(0), P(0, *T)]
    cliff = [M(1, "Z"), P(0, 1, 1, cond=0), H(0), P(0, *T)]     # S if m
    assert D(pauli, 2) == 1                             # only the T's own outcome
    assert D(cliff, 2) == 2                             # T waits for m
    deferred = [M(1, "Z"), P(0, 1, 1, cond=0), P(0, *T)]        # S^m commutes with T
    assert D(deferred, 2) == 1


def test_gate_costs_follow_flasq_table():
    p, tr = Params(), 1.0
    g = lambda **kw: gate_cost(Node(target=0, **kw), p, tr)
    T = 1.5 * p.v_cult + tr + 6
    assert g(kind="P", num=1, k=2).vol == T and g(kind="P", num=1, k=2).depth == 1
    assert g(kind="P", num=-1, k=2).n_T == 1                                   # T dagger
    assert g(kind="P", num=2, k=2).vol == 5.5                                  # = S
    assert g(kind="P", num=4, k=2).vol == 0                                    # = Z
    assert g(kind="H").vol == 7 and g(kind="M", basis="X").vol == 0
    assert g(kind="X", controls=(1,)).vol == 5                                 # CNOT
    assert g(kind="P", controls=(1,), num=1, k=0).vol == 5                     # CZ
    assert g(kind="P", controls=(1,), num=1, k=1).n_T == 3                     # CS
    tof, and_ = g(kind="X", controls=(1, 2)), g(kind="X", controls=(1, 2), is_and=True)
    assert tof.vol == 4 * p.v_cult + 5 * tr + 5 + 68 and tof.depth == 2
    assert and_.vol == 4 * p.v_cult + 2 * tr + 5 + 64 and and_.depth == 1
    assert g(kind="X").vol == 0                                                # Pauli


@pytest.mark.parametrize("n", [2, 3, 4, 6])
def test_adder_T_counts(n):
    assert analyse(textbook_adder(n), 1.0)["n_T"] == 8 * (n - 1)   # FLASQ Toffoli = 4 T
    assert analyse(gidney_adder(n), 1.0)["n_T"] == 4 * (n - 1)      # Gidney 2018


def test_adder_qubits():
    n = 4
    a = analyse(textbook_adder(n), 1.0)
    assert a["Q"] == 2 * n + (n - 1)                    # all carries live at the top


def test_share_controls_costs_one_qubit():
    gates = [X(2, 0, 1), X(3, 0, 1)]
    ref = to_dag(gates, 4)
    shared = ShareControls().apply(ref, ShareControls().sites(ref)[0])
    assert analyse(shared, 1.0)["Q"] == analyse(ref, 1.0)["Q"] + 1


def test_evaluate_shapes_and_binding():
    dag = gidney_adder(4)
    roomy = evaluate(dag, N=200, t_react=5.0)
    tight = evaluate(dag, N=12, t_react=0.1)
    assert roomy["binding"] == "reaction" and tight["binding"] == "space"
    assert tight["feasible"] and not evaluate(dag, N=5, t_react=1.0)["feasible"]
    assert roomy["C"] > 0 and tight["S"] > roomy["V"]