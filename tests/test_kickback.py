"""
Phase kick back: the adder on arbitrary wires, the gradient register, and
the KickBack move (legality, correctness in every order, failure detection,
interaction with Slide, and the cost model's qubit count).
"""
import itertools
from dataclasses import replace

import numpy as np
import pytest

from ..circuits import (INIT, adder_gates, ctrl_adder_lean, ctrl_adder_mid,
                           gradient_prep, qft, to_dag)
from ..cost import analyse
from ..moves import KickBack, Slide
from ..verify import equivalent, run_branch

KB = KickBack()


def _classical(gates, bits):
    """Run a list of X / INIT / RELEASE gates on a dict of classical bits."""
    bits = dict(bits)
    for g in gates:
        if g["kind"] == "INIT":
            bits[g["target"]] = 0
        elif g["kind"] == "X":
            if all(bits[c] for c in g["controls"]):
                bits[g["target"]] ^= 1
        elif g["kind"] == "RELEASE":
            assert bits.pop(g["target"]) == 0, "dirty release"
    return bits


@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("zero_top", [False, True])
def test_adder_gates_arithmetic(m, zero_top):
    """b <- a + b mod 2^m on every input, with and without a zero top addend bit."""
    if m == 1 and zero_top:
        return
    a = list(range(m))
    b = list(range(m, 2 * m))
    c = [None] + list(range(2 * m, 3 * m - 1))
    if zero_top:
        a[m - 1] = None
    gates = adder_gates(a, b, c, gidney=False)
    na = m - 1 if zero_top else m
    for av, bv in itertools.product(range(2 ** na), range(2 ** m)):
        bits = {a[i]: (av >> i) & 1 for i in range(na)}
        bits |= {b[i]: (bv >> i) & 1 for i in range(m)}
        out = _classical(gates, bits)
        assert sum(out[b[i]] << i for i in range(m)) == (av + bv) % 2 ** m
        assert all(out[a[i]] == (av >> i) & 1 for i in range(na))


@pytest.mark.parametrize("m", [2, 3])
def test_gidney_form_matches_unitary_form(m):
    a = list(range(m - 1)) + [None]
    b = list(range(m - 1, 2 * m - 1))
    c = [None] + list(range(2 * m - 1, 3 * m - 2))
    n_in = 2 * m - 1
    u = to_dag(adder_gates(a, b, c, gidney=False), n_inputs=n_in)
    g = to_dag(adder_gates(a, b, c, gidney=True), n_inputs=n_in)
    assert equivalent(u, g)


@pytest.mark.parametrize("b", [2, 3, 4])
def test_gradient_state_is_an_eigenstate_of_addition(b):
    """gradient_prep makes |Phi_b>, and adding k multiplies it by exp(2 pi i k/2^b)."""
    reg = list(range(b))                       # little-endian
    st = np.ones(1, complex)
    for p_ in reversed(range(b)):              # build MSB-first tensor product
        g = [x for x in gradient_prep(reg) if x["target"] == reg[p_] and x["kind"] == "P"][0]
        q = np.array([1, np.exp(1j * np.pi * g["num"] / 2 ** g["k"])]) / np.sqrt(2)
        st = np.kron(st, q) if p_ < b - 1 else q
    # index of the kron is sum bit_p 2^p (MSB first): matches integer y
    expect = np.exp(-2j * np.pi * np.arange(2 ** b) / 2 ** b) / np.sqrt(2 ** b)
    assert np.allclose(st, expect)
    for k in range(2 ** b):
        assert np.allclose(np.roll(st, k), np.exp(2j * np.pi * k / 2 ** b) * st)


def _site_on(d, q):
    return [s for s in KB.sites(d) if d.nodes[s].target == q][0]


@pytest.mark.parametrize("n", [3, 4])
@pytest.mark.parametrize("inverse", [False, True])
def test_each_site_alone(n, inverse):
    d0 = qft(n, swaps=False, inverse=inverse)
    sites = KB.sites(d0)
    assert len(sites) == n - 1                 # one run per layer with rotations
    for s in sites:
        d = KB.apply(d0, s)
        d.validate()
        assert equivalent(d0, d)


@pytest.mark.parametrize("inverse", [False, True])
def test_every_ordered_subset_qft3(inverse):
    """Register placement must respect the order of earlier additions: an
    earlier version placed per register qubit and interleaved two additions."""
    d0 = qft(3, swaps=False, inverse=inverse)
    qs = sorted(d0.nodes[s].target for s in KB.sites(d0))
    for r in range(1, len(qs) + 1):
        for perm in itertools.permutations(qs, r):
            d = d0
            for q in perm:
                d = KB.apply(d, _site_on(d, q))
                d.validate()
            assert equivalent(d0, d), perm


def test_corruptions_are_caught():
    d0 = qft(3, swaps=False)
    e = KB.apply(d0, _site_on(d0, 0))
    data = set(d0.inputs)
    fix = [i for i, nd in e.nodes.items()
           if nd.kind == "P" and nd.cond is not None and set(nd.wires) <= data]
    add_fix = [i for i, nd in e.nodes.items()
               if nd.kind == "P" and nd.cond is not None and not set(nd.wires) <= data]
    prep = [i for i, nd in e.nodes.items() if nd.kind == "P" and not nd.controls and nd.k == 2]
    for i in (fix[0], add_fix[0]):
        bad = e.copy()
        bad.remove(i)
        assert not equivalent(d0, bad)
    bad = e.copy()
    bad.replace(prep[0], replace(bad.nodes[prep[0]], num=-bad.nodes[prep[0]].num))
    assert not equivalent(d0, bad)


def test_register_end_is_not_a_slide_site():
    """Sliding the register's M_Z back through its own prep would consume
    |Phi_b> before a later kick back uses it (found by exhaustive search)."""
    d = KB.apply(qft(4, swaps=False), _site_on(qft(4, swaps=False), 2))
    reg = d.meta["gradient"][1]
    assert not any(d.nodes[s].target in reg for s in Slide().sites(d))
    d = KB.apply(d, _site_on(d, 0))            # uses register bits the first did not
    assert equivalent(qft(4, swaps=False), d, trials=1)


def test_conditioned_rotations_are_not_sites():
    """After an output measurement slides back, its rotations are conditioned
    and kick back no longer applies to them (it competes with measuring early)."""
    d = qft(3, swaps=False, measure=True)
    before = len(KB.sites(d))
    sl = Slide()
    for _ in range(4):
        s = [x for x in sl.sites(d) if d.nodes[x].target == 0]
        if not s:
            break
        d = sl.apply(d, s[0])
    assert len(KB.sites(d)) < before


def test_register_counts_from_first_joint_gate():
    """The register's H and phase prep does not hold it from time 0: Q counts
    a wire from its first gate that touches another wire."""
    d0 = qft(5, swaps=False)
    late = KB.apply(d0, _site_on(d0, 3))      # last layer with rotations
    a0, a = analyse(d0, 1.0), analyse(late, 1.0)
    b = late.meta["gradient"][0]
    assert a["Q"] - a0["Q"] <= b + 2 * 1 + 1  # register, one AND, one carry, slack


def test_wide_layer_saves_volume_narrow_layer_costs():
    d0 = qft(5, swaps=False)
    v0 = analyse(d0, 0.8)["V"]
    assert analyse(KB.apply(d0, _site_on(d0, 0)), 0.8)["V"] < v0
    assert analyse(KB.apply(d0, _site_on(d0, 3)), 0.8)["V"] > v0


# ---------- the "mid" variant: controlled adder, no AND-of-addend ancillas ----------

MID = KickBack("mid")


def _unitary_form(gates):
    """Replace each M_X + CZ fixup by a Toffoli uncompute, for classical runs."""
    out, skip = [], False
    for i, g in enumerate(gates):
        if skip:
            skip = False
            continue
        if g["kind"] == "M":
            fx = gates[i + 1]
            out.append(dict(kind="X", target=g["target"], controls=(fx["controls"][0], fx["target"])))
            out.append(dict(kind="RELEASE", target=g["target"], clean=True))
            skip = True
        else:
            out.append(g)
    return out


@pytest.mark.parametrize("which", ["mid", "lean"])
@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("zero_top", [False, True])
def test_controlled_adders_arithmetic(which, m, zero_top):
    """b <- b + q*a mod 2^m on every input; a, q restored; ancillas clean."""
    if m == 1 and zero_top:
        return
    na = m - 1 if zero_top else m
    q, a = 0, list(range(1, 1 + na)) + ([None] if zero_top else [])
    b = list(range(1 + na, 1 + na + m))
    nxt = 1 + na + m
    if which == "mid":
        gates = _unitary_form(ctrl_adder_mid(q, a, b, [None] + list(range(nxt, nxt + m - 1))))
    else:
        gates = ctrl_adder_lean(q, a, b, nxt)
    for qv, av, bv in itertools.product((0, 1), range(2 ** na), range(2 ** m)):
        bits = {q: qv} | {a[i]: (av >> i) & 1 for i in range(na)}
        bits |= {b[i]: (bv >> i) & 1 for i in range(m)}
        out = _classical(gates, bits)
        assert sum(out[b[i]] << i for i in range(m)) == (bv + qv * av) % 2 ** m
        assert all(out[a[i]] == (av >> i) & 1 for i in range(na)) and out[q] == qv
        assert set(out) == set(bits)


@pytest.mark.parametrize("m", [2, 3])
def test_measured_mid_adder_matches_lean(m):
    q, a, b, n_in = 0, list(range(1, m)) + [None], list(range(m, 2 * m)), 2 * m
    mid = to_dag(ctrl_adder_mid(q, a, b, [None] + list(range(n_in, n_in + m - 1))), n_inputs=n_in)
    lean = to_dag(ctrl_adder_lean(q, a, b, n_in), n_inputs=n_in)
    assert equivalent(lean, mid)


@pytest.mark.parametrize("inverse", [False, True])
def test_mid_every_ordered_subset_qft3(inverse):
    d0 = qft(3, swaps=False, inverse=inverse)
    for perm in [(0,), (1,), (0, 1), (1, 0)]:
        d = d0
        for q in perm:
            d = MID.apply(d, [s for s in MID.sites(d) if d.nodes[s].target == q][0])
            d.validate()
        assert equivalent(d0, d), perm


def test_mid_each_site_qft4():
    d0 = qft(4, swaps=False)
    for s in MID.sites(d0):
        assert equivalent(d0, MID.apply(d0, s), trials=2)


def test_fast_and_mid_share_one_register():
    d0 = qft(3, swaps=False)
    for order in [((0, KB), (1, MID)), ((1, MID), (0, KB)), ((0, MID), (1, KB))]:
        d = d0
        for q, mv in order:
            d = mv.apply(d, [s for s in mv.sites(d) if d.nodes[s].target == q][0])
        assert equivalent(d0, d)


def test_mid_uses_fewer_qubits_than_fast():
    d0 = qft(6, swaps=False)
    f = analyse(KB.apply(d0, _site_on(d0, 0)), 0.8)
    m = analyse(MID.apply(d0, _site_on(d0, 0)), 0.8)
    assert m["Q"] < f["Q"] and m["n_T"] <= f["n_T"] + 4 + 1e-9