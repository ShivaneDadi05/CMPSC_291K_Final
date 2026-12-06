"""
Entirely claude-generated
"""

from ..dag import CircuitDAG
from ..verify import equivalent

# Gate-list helpers. cond is the index of the M gate in the same list.
def INIT(w): return dict(kind="INIT", target=w)
def X(t, *c, **kw): return dict(kind="X", target=t, controls=tuple(c), **kw)
def P(t, num, k, *c, **kw): return dict(kind="P", target=t, controls=tuple(c), num=num, k=k, **kw)
def H(w): return dict(kind="H", target=w)
def M(w, basis): return dict(kind="M", target=w, basis=basis)
def REL(w): return dict(kind="RELEASE", target=w, clean=True)

T, TD, S = (1, 2), (-1, 2), (1, 1)
x, y, s, t = 0, 1, 2, 3          # inputs x, y, s; ancilla t
INPUTS3 = [0, 1, 2]

# Toffoli x,y -> t, use t, Toffoli x,y -> t: the unoptimized reference.
REFERENCE = [INIT(t), X(t, x, y), X(s, t), X(t, x, y), REL(t)]


def and_gates():
    """Gidney's 4-T temporary AND into a fresh |0> target."""
    return [H(t), P(t, *T), X(t, x), P(t, *TD), X(t, y), P(t, *T),
            X(t, x), P(t, *TD), X(t, y), H(t), P(t, *S)]


def test_identical_circuits():
    assert equivalent((REFERENCE, INPUTS3), (REFERENCE, INPUTS3))


def test_and_decomposition_matches_toffoli_on_zero():
    new = [INIT(t), *and_gates(), X(s, t), X(t, x, y), REL(t)]
    assert equivalent((REFERENCE, INPUTS3), (new, INPUTS3))


def test_measure_away():
    new = [INIT(t), X(t, x, y, is_and=True), X(s, t), M(t, "X"),
           P(y, 1, 0, x, cond=3)]                 # CZ(x, y) if m = 1
    assert equivalent((REFERENCE, INPUTS3), (new, INPUTS3))


def test_missing_fixup_is_caught():
    new = [INIT(t), X(t, x, y, is_and=True), X(s, t), M(t, "X")]
    # A random superposition exposes it within a single input...
    assert not equivalent((REFERENCE, INPUTS3), (new, INPUTS3))
    # ...while basis inputs each look fine alone (the error is a relative sign
    # between inputs), so only the cross-input comparison catches it.
    r = equivalent((REFERENCE, INPUTS3), (new, INPUTS3), trials=8, basis_inputs=True)
    assert not r and "depends on the input" in r.reason


def test_wrong_basis_is_caught():
    """Measuring t in Z reveals x AND y and collapses the data."""
    new = [INIT(t), X(t, x, y, is_and=True), X(s, t), M(t, "Z")]
    assert not equivalent((REFERENCE, INPUTS3), (new, INPUTS3))


def test_dirty_release_is_caught():
    new = [INIT(t), X(t, x, y), X(s, t), REL(t)]   # forgot the uncompute
    r = equivalent((REFERENCE, INPUTS3), (new, INPUTS3))
    assert not r and "released" in r.reason


def test_and_flag_onto_one_is_caught():
    new = [INIT(t), X(t), X(t, x, y, is_and=True), X(s, t), X(t, x, y), X(t), REL(t)]
    r = equivalent((REFERENCE, INPUTS3), (new, INPUTS3))
    assert not r and "AND" in r.reason


def test_measure_early():
    """t receives (xy, z, z, xy); t is used after the second gate. Measuring
    right after it leaves the fixup CZ(x,y) Z_z."""
    xx, yy, z, ss, tt = 0, 1, 2, 3, 4
    ins = [0, 1, 2, 3]
    ref = [INIT(tt), X(tt, xx, yy), X(tt, z), X(ss, tt), X(tt, z), X(tt, xx, yy), REL(tt)]
    new = [INIT(tt), X(tt, xx, yy), X(tt, z), X(ss, tt), M(tt, "X"),
           P(yy, 1, 0, xx, cond=4), P(z, 1, 0, cond=4)]
    assert equivalent((ref, ins), (new, ins))
    wrong = new[:-1]                               # drop the Z on z
    assert not equivalent((ref, ins), (wrong, ins))


def test_measure_control_early():
    """Griffiths-Niu: q1 is only a control after its H, so its final Z
    measurement slides back and the controlled-S becomes a classically
    controlled S. Outcomes are real outputs here, with unequal probabilities."""
    q0, q1 = 0, 1
    ins = [0, 1]
    ref = [H(q1), P(q0, *S, q1), H(q0), M(q0, "Z"), M(q1, "Z")]
    new = [H(q1), M(q1, "Z"), P(q0, *S, cond=1), H(q0), M(q0, "Z")]
    assert equivalent((ref, ins), (new, ins))
    wrong = [H(q1), M(q1, "Z"), P(q0, -1, 1, cond=1), H(q0), M(q0, "Z")]  # S^dag
    assert not equivalent((ref, ins), (wrong, ins))


def test_accepts_dags():
    new = [INIT(t), X(t, x, y, is_and=True), X(s, t), M(t, "X"), P(y, 1, 0, x, cond=3)]
    a = CircuitDAG.from_gates(REFERENCE, n_inputs=3)
    b = CircuitDAG.from_gates(new, n_inputs=3)
    assert equivalent(a, b)


def chain_of_measured_ands(n_ands: int, with_fixups: bool):
    """n_ands temporary ANDs on fresh ancillas, each copied to s then measured away."""
    gates, ins = [], [0, 1, 2]
    for j in range(n_ands):
        a = 3 + j
        gates += [INIT(a), X(a, 0, 1, is_and=True), X(2, a)]
        m = len(gates)
        gates.append(M(a, "X"))
        if with_fixups:
            gates.append(P(1, 1, 0, 0, cond=m))
    ref = []
    for j in range(n_ands):
        a = 3 + j
        ref += [INIT(a), X(a, 0, 1), X(2, a), X(a, 0, 1), REL(a)]
    return (ref, ins), (gates, ins)


def test_sampled_mode_matches_enumeration():
    ref, new = chain_of_measured_ands(3, with_fixups=True)
    assert equivalent(ref, new)                          # 8 records, enumerated
    assert equivalent(ref, new, max_records=2, samples=16)   # forced sampling


def test_sampled_mode_on_many_measurements():
    ref, good = chain_of_measured_ands(12, with_fixups=True)   # 4096 records
    assert equivalent(ref, good, trials=2)
    _, bad = chain_of_measured_ands(12, with_fixups=False)
    assert not equivalent(ref, bad, trials=2)


def test_gate_conditioned_on_two_measurements():
    """Both slide columns combined. q is an output qubit controlling a Toffoli
    pair onto ancilla t. Measure q early: the Toffolis become CNOTs if m_q.
    Then measure t early past the second one: Z on x if m_q and m_t."""
    q, xx, ss, tt = 0, 1, 2, 3
    ins = [0, 1, 2]
    ref = [INIT(tt), X(tt, q, xx), X(ss, tt), X(tt, q, xx), REL(tt), M(q, "Z")]
    new = [M(q, "Z"), INIT(tt), X(tt, xx, cond=0), X(ss, tt), M(tt, "X"),
           P(xx, 1, 0, cond=[[0, 4]])]
    assert equivalent((ref, ins), (new, ins))
    only_mt = new[:-1] + [P(xx, 1, 0, cond=4)]         # forgot the 'and m_q'
    assert not equivalent((ref, ins), (only_mt, ins))


def test_parity_condition_merges_two_fixups():
    """Two measured-away ANDs on the same controls leave two CZs. They equal
    one CZ applied when the two outcomes differ."""
    ref, two = chain_of_measured_ands(2, with_fixups=True)
    gates, ins = two
    m_idx = [i for i, g in enumerate(gates) if g["kind"] == "M"]
    merged = [g for g in gates if g["kind"] != "P"] 
    shift = {old: new for new, old in enumerate(i for i, g in enumerate(gates) if g["kind"] != "P")}
    merged.append(P(1, 1, 0, 0, cond=[[shift[m_idx[0]]], [shift[m_idx[1]]]]))
    assert equivalent(ref, (merged, ins))
    wrong = merged[:-1] + [P(1, 1, 0, 0, cond=[[shift[m_idx[0]], shift[m_idx[1]]]])]   # AND, not XOR
    assert not equivalent(ref, (wrong, ins))
