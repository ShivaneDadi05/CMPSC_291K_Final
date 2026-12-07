"""The cancel/merge pass: each rule, what blocks it, and random circuits."""
import random

import pytest

from ..circuits import H, INIT, M, P, RELEASE, X, fanout, gidney_adder, qft, textbook_adder, to_dag
from ..cost import analyse
from ..env import prepare
from ..moves import KickBack
from ..passes import cancel_merge
from ..verify import equivalent, run_branch

import itertools
import numpy as np


def same_branches(a, b, seed=0):
    """Stronger than equivalence, and usable when measurements are not
    harmless: for every assignment of outcomes to measured wires, both
    circuits give the same (unnormalized) final vector on random inputs."""
    ga, gb = a.to_gates(), b.to_gates()
    wires = sorted({g["target"] for g in ga if g["kind"] == "M"})
    assert wires == sorted({g["target"] for g in gb if g["kind"] == "M"})
    rng = np.random.default_rng(seed)
    n = len(a.inputs)
    for _ in range(2):
        psi = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
        for bits in itertools.product((0, 1), repeat=len(wires)):
            out = dict(zip(wires, bits))
            va = run_branch(ga, a.inputs, psi, tuple(out[g["target"]] for g in ga if g["kind"] == "M"))[0]
            vb = run_branch(gb, b.inputs, psi, tuple(out[g["target"]] for g in gb if g["kind"] == "M"))[0]
            if not np.allclose(va, vb, atol=1e-9):
                return False
    return True


def kinds(dag):
    return sorted((g["kind"], g["target"], tuple(sorted(g["controls"])), g["num"], g["k"])
                  for g in dag.to_gates())


def check(gates, n_inputs, expect_len):
    d = to_dag(gates, n_inputs)
    c = cancel_merge(d)
    c.validate()
    assert equivalent(d, c)
    assert len(c.nodes) == expect_len, c.to_gates()
    assert len(cancel_merge(c).nodes) == len(c.nodes)       # fixpoint
    return c


def test_adjacent_inverse_pairs_cancel():
    check([X(0), X(0)], 1, 0)
    check([X(1, 0), X(1, 0)], 2, 0)
    check([X(2, 0, 1), X(2, 1, 0)], 3, 0)                    # control order does not matter
    check([H(0), H(0)], 1, 0)
    check([P(0, 1, 2), P(0, -1, 2)], 1, 0)                   # T then T-dagger


def test_pairs_cancel_across_commuting_gates():
    # two CNOTs 0 -> 2 with gates between that only use wire 0 as a control
    # and wire 2 as an X target
    check([X(2, 0), X(1, 0), P(0, 1, 2), X(2, 1), X(2, 0)], 3, 3)


def test_blocked_by_a_gate_that_does_not_commute():
    check([X(1, 0), H(0), X(1, 0)], 2, 3)                    # H on the control
    check([X(1, 0), P(1, 1, 2), X(1, 0)], 2, 3)              # phase on the X target
    check([X(2, 0, 1), X(3, 2), X(2, 0, 1)], 4, 3)           # compute / use / uncompute stays


def test_phases_add():
    c = check([P(0, 1, 2), P(0, 1, 2)], 1, 1)                # T T = S
    assert kinds(c) == [("P", 0, (), 1, 1)]
    c = check([P(0, 1, 1), P(0, 1, 1)], 1, 1)                # S S = Z
    assert kinds(c) == [("P", 0, (), 1, 0)]
    c = check([P(0, 1, 2), P(0, 1, 1), P(0, 1, 2)], 1, 1)    # T S T = Z
    assert kinds(c) == [("P", 0, (), 1, 0)]
    c = check([P(0, 1, 1), P(0, 1, 2)], 1, 1)                # S T = T^3, stored as -T^5... check value only
    c = check([P(1, 1, 2, 0), P(0, 1, 2, 1)], 2, 1)          # controlled phase is symmetric
    assert kinds(c)[0][3:] == (1, 1)
    check([P(0, 1, 0), P(0, 1, 0)], 1, 0)                    # Z Z


def _two_fixups(c1, c2, gate):
    # two ancillas in |+>, entangled with data, measured in X; then two
    # conditioned copies of a self-inverse gate
    return [INIT(2), H(2), X(0, 2), INIT(3), H(3), X(1, 3),
            M(2, "Z"), M(3, "Z"), dict(gate, cond=c1), dict(gate, cond=c2)]


def test_conditioned_self_inverse_gates_fuse_with_xor():
    for gate in (P(1, 1, 0, 0), X(0), P(0, 1, 0)):
        g = _two_fixups(6, 7, gate)                           # if m6 ; if m7
        d = to_dag(g, 2)
        c = cancel_merge(d)
        assert same_branches(d, c) and len(c.nodes) == len(d.nodes) - 1
        fused = [n for n in c.nodes.values() if n.cond is not None]
        assert len(fused) == 1 and len(fused[0].cond) == 2   # m6 XOR m7


def test_same_condition_twice_disappears():
    d = to_dag(_two_fixups(6, 6, P(1, 1, 0, 0)), 2)
    c = cancel_merge(d)
    assert same_branches(d, c) and not any(n.cond for n in c.nodes.values())


def test_conditioned_and_unconditioned_fuse_to_a_negated_condition():
    g = [INIT(1), H(1), X(0, 1), M(1, "Z"), P(0, 1, 0), dict(P(0, 1, 0), cond=3)]
    d = to_dag(g, 1)
    c = cancel_merge(d)
    assert same_branches(d, c) and len(c.nodes) == len(d.nodes) - 1
    assert [n.cond for n in c.nodes.values() if n.cond is not None] == [((), (3,))]   # if NOT m


def test_conditioned_non_self_inverse_phases_are_left_alone():
    g = _two_fixups(6, 7, P(0, 1, 2))                         # two conditioned T gates
    d = to_dag(g, 2)
    assert len(cancel_merge(d).nodes) == len(d.nodes)


def test_empty_ancilla_wires_are_removed():
    check([INIT(1), RELEASE(1), X(0)], 1, 1)
    check([INIT(1), X(1, 0), X(1, 0), RELEASE(1)], 1, 0)      # compute, uncompute, then the wire
    d = to_dag([INIT(1), M(1, "X"), dict(P(0, 1, 0), cond=1)], 1)
    assert len(cancel_merge(d).nodes) == 3                    # its outcome is read: kept


def test_register_is_never_touched():
    kb = KickBack("fast")
    d0 = qft(3, swaps=False, inverse=True)                    # subtraction: X flips on the register
    d = d0
    for _ in range(2):
        d = kb.apply(d, kb.sites(d)[0])
    reg = set(d.meta["gradient"][1])
    before = sum(1 for n in d.nodes.values() if reg & set(n.wires))
    c = cancel_merge(d)
    assert sum(1 for n in c.nodes.values() if reg & set(n.wires)) == before
    assert equivalent(d0, c)


@pytest.mark.parametrize("make", [lambda: textbook_adder(4), lambda: gidney_adder(4),
                                  lambda: qft(5, swaps=False), lambda: qft(4, measure=True)])
def test_reference_circuits_have_nothing_to_cancel(make):
    d = make()
    assert len(cancel_merge(d).nodes) == len(d.nodes)


def test_fanout_spare_cnots_cancel_in_pairs():
    d = fanout(4)
    c = cancel_merge(d)
    assert equivalent(d, c)
    assert sum(1 for n in c.nodes.values() if len(n.controls) == 1) == 0
    assert sum(1 for n in c.nodes.values() if len(n.controls) == 2) == 4


def _random_circuit(rng, n=4, length=14):
    g = []
    for _ in range(length):
        r = rng.random()
        ws = rng.sample(range(n), 3)
        if g and r < 0.3:                                     # repeat an earlier gate: makes pairs
            g.append(dict(rng.choice(g)))
        elif r < 0.55:
            g.append(X(ws[0], *ws[1:1 + rng.randint(0, 2)]))
        elif r < 0.9:
            g.append(P(ws[0], rng.choice([1, -1, 3]), rng.randint(0, 3), *ws[1:1 + rng.randint(0, 1)]))
        else:
            g.append(H(ws[0]))
    return g


@pytest.mark.parametrize("seed", range(40))
def test_random_unitary_circuits(seed):
    rng = random.Random(seed)
    d = to_dag(_random_circuit(rng), 4)
    c = cancel_merge(d)
    c.validate()
    assert equivalent(d, c)
    assert analyse(c, 1.0)["V"] <= analyse(d, 1.0)["V"] + 1e-9


@pytest.mark.parametrize("seed", range(30))
def test_random_circuits_with_conditions(seed):
    """Data gates, then ancillas measured, then random conditioned Paulis and
    CZs (often repeated), mixed with more data gates."""
    rng = random.Random(1000 + seed)
    g = _random_circuit(rng, n=3, length=5)
    ms = []
    for a in (3, 4):
        g += [INIT(a), H(a), X(rng.randrange(3), a)]
        ms.append(len(g))
        g.append(M(a, rng.choice("XZ")))
    pool = [P(0, 1, 0), P(1, 1, 0, 2), X(1), P(2, 1, 0, 0), X(0)]
    for _ in range(8):
        gate = dict(rng.choice(pool))
        r = rng.random()
        if r < 0.4:
            gate["cond"] = rng.choice(ms)
        elif r < 0.6:
            gate["cond"] = [[ms[0], ms[1]]]
        elif r < 0.75:
            gate["cond"] = [[ms[0]], [ms[1]]]
        g.append(gate)
        if rng.random() < 0.3:
            g += _random_circuit(rng, n=3, length=1)
    d = to_dag(g, 3)
    c = cancel_merge(d)
    c.validate()
    assert same_branches(d, c, seed)


def test_prepare_can_switch_the_pass_off():
    d = fanout(3)
    assert len(prepare(d, cancel=False).nodes) == len(d.nodes)
    assert len(prepare(d).nodes) < len(d.nodes)