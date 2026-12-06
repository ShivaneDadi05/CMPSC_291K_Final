"""
Entirely claude-generated
"""

import itertools

import numpy as np
import pytest

from .. import circuits
from ..circuits import gidney_adder, qft, textbook_adder
from ..verify import equivalent, run_branch


def basis(bits: list[int]) -> np.ndarray:
    v = np.zeros(2 ** len(bits), dtype=complex)
    v[int("".join(map(str, bits)), 2)] = 1
    return v


def int_to_bits_le(x: int, n: int) -> list[int]:
    return [(x >> i) & 1 for i in range(n)]


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_textbook_adder_adds(n):
    """Every input pair: a unchanged, b becomes a + b mod 2^n, carries clean."""
    dag = textbook_adder(n)
    gates, inputs = dag.to_gates(), list(dag.inputs)
    for a, b in itertools.product(range(2 ** n), repeat=2):
        bits_in = int_to_bits_le(a, n) + int_to_bits_le(b, n)
        out, _, _ = run_branch(gates, inputs, basis(bits_in), record=())
        want = basis(int_to_bits_le(a, n) + int_to_bits_le((a + b) % 2 ** n, n))
        assert np.allclose(out, want), (n, a, b)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_gidney_adder_equivalent_to_textbook(n):
    assert equivalent(textbook_adder(n), gidney_adder(n))


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_adder_gate_counts(n):
    tb = textbook_adder(n).to_gates()
    gd = gidney_adder(n).to_gates()
    tof = lambda g: g["kind"] == "X" and len(g["controls"]) == 2
    assert sum(tof(g) for g in tb) == 2 * (n - 1)           # compute + uncompute
    assert sum(tof(g) for g in gd) == n - 1                 # compute only, as ANDs
    assert all(g["is_and"] for g in gd if tof(g))
    assert sum(g["kind"] == "M" for g in gd) == n - 1       # one per carry


def dft(n: int) -> np.ndarray:
    N = 2 ** n
    w = np.exp(2j * np.pi / N)
    return np.array([[w ** (j * k) for j in range(N)] for k in range(N)]) / np.sqrt(N)


def circuit_matrix(dag) -> np.ndarray:
    gates, inputs = dag.to_gates(), list(dag.inputs)
    cols = []
    for j in range(2 ** len(inputs)):
        e = np.zeros(2 ** len(inputs), dtype=complex)
        e[j] = 1
        cols.append(run_branch(gates, inputs, e, record=())[0])
    return np.array(cols).T


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_qft_is_the_dft(n):
    assert np.allclose(circuit_matrix(qft(n)), dft(n))


@pytest.mark.parametrize("n", [2, 3, 4])
def test_inverse_qft(n):
    assert np.allclose(circuit_matrix(qft(n, inverse=True)), dft(n).conj().T)


def test_approximate_qft_differs_only_when_truncating():
    assert np.allclose(circuit_matrix(qft(4, max_k=4)), dft(4))      # nothing dropped
    assert not np.allclose(circuit_matrix(qft(4, max_k=2)), dft(4))  # R_3, R_4 dropped


def test_measured_qft_builds_and_round_trips():
    dag = qft(3, measure=True)
    assert sum(g["kind"] == "M" for g in dag.to_gates()) == 3
    assert equivalent(dag, dag)