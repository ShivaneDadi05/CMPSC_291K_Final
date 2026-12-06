"""
Algorithms to test out the RL agent built as a DAG

Wire layout and bit order
-------------------------
Inputs are wires 0..n_inputs-1; ancillas get the next wire ids. A register's
first wire is its most significant bit, matching the order verify.py uses
when it flattens a state (the first wire is the leading index). The adder
stores numbers little-endian in its registers (a_0 is the least significant
bit), so its wires are listed accordingly in the docstring.

Sources
-------
Adder: https://arxiv.org/html/1709.06648. 
Each carry c_{i+1} = MAJ(a_i, b_i, c_i) = c_i XOR ((a_i XOR c_i) AND (b_i XOR c_i)) is
computed into a fresh ancilla and later uncomputed. `textbook_adder` does both steps with plain 
Toffolis (unitary uncompute); `gidney_adder` is the published version (temporary AND, uncompute 
by X measurement and a CZ fixup). 

QFT: QCQI,
Section 5.1 (Fig. 5.1): H on each qubit, then controlled R_k = diag(1, exp(2 pi i / 2^k))
from each later qubit, then swaps to reverse the order.

Approximate QFT (dropping small rotations): https://arxiv.org/html/quant-ph/0201067v1 .
"""

from __future__ import annotations

from .dag import CircuitDAG


# ---------- gate-list helpers ----------

def INIT(w): return dict(kind="INIT", target=w)
def X(t, *c, **kw): return dict(kind="X", target=t, controls=tuple(c), **kw)
def P(t, num, k, *c, **kw): return dict(kind="P", target=t, controls=tuple(c), num=num, k=k, **kw)
def H(w): return dict(kind="H", target=w)
def M(w, basis="Z"): return dict(kind="M", target=w, basis=basis)
def RELEASE(w): return dict(kind="RELEASE", target=w, clean=True)


def to_dag(gates: list[dict], n_inputs: int) -> CircuitDAG:
    dag = CircuitDAG.from_gates(gates, n_inputs=n_inputs)
    dag.validate()
    return dag


# ---------- adders ----------

def adder_wires(n: int):
    """a_i = wire i, b_i = wire n+i, carry c_i (i = 1..n-1) = wire 2n+i-1.
    Index 0 of each register is the least significant bit."""
    a = list(range(n))
    b = list(range(n, 2 * n))
    c = [None] + list(range(2 * n, 3 * n - 1))     # c[0] is the constant 0
    return a, b, c


def _adder(n: int, gidney: bool) -> list[dict]:
    """b <- a + b mod 2^n, a unchanged, every carry ancilla returned clean."""
    a, b, c = adder_wires(n)
    g: list[dict] = []
    # compute carries c_1 .. c_{n-1}
    for i in range(n - 1):
        if i > 0:
            g += [X(a[i], c[i]), X(b[i], c[i])]        # a_i ^= c_i, b_i ^= c_i
        g.append(INIT(c[i + 1]))
        g.append(X(c[i + 1], a[i], b[i], is_and=gidney))   # (a^c)(b^c)
        if i > 0:
            g.append(X(c[i + 1], c[i]))                # c_{i+1} = MAJ(a_i, b_i, c_i)
    # top bit: no carry out (mod 2^n)
    if n > 1:
        g.append(X(b[n - 1], c[n - 1]))
    g.append(X(b[n - 1], a[n - 1]))
    # uncompute carries from the top, writing sum bits on the way down
    for i in reversed(range(n - 1)):
        if i > 0:
            g.append(X(c[i + 1], c[i]))                # c_{i+1} back to (a^c)(b^c)
        if gidney:
            m = len(g)
            g.append(M(c[i + 1], "X"))
            g.append(P(b[i], 1, 0, a[i], cond=m))      # CZ(a_i^c_i, b_i^c_i) if m = 1
        else:
            g.append(X(c[i + 1], a[i], b[i]))          # unitary uncompute
            g.append(RELEASE(c[i + 1]))
        if i > 0:
            g.append(X(a[i], c[i]))                    # restore a_i
        g.append(X(b[i], a[i]))                        # b_i = a_i ^ b_i ^ c_i
    return g


def textbook_adder(n: int) -> CircuitDAG:
    """Ripple-carry adder, Toffoli compute and Toffoli uncompute per carry:
    2(n-1) Toffolis. This is the input the agent starts from."""
    return to_dag(_adder(n, gidney=False), n_inputs=2 * n)


def gidney_adder(n: int) -> CircuitDAG:
    """Gidney 2018: temporary AND per carry, uncomputed by measurement.
    4(n-1) T gates. The literature reference the moves should reach."""
    return to_dag(_adder(n, gidney=True), n_inputs=2 * n)


# ---------- QFT ----------

def _qft(n: int, swaps: bool, max_k: int | None, inverse: bool) -> list[dict]:
    """R_k = diag(1, e^{2 pi i/2^k}) = P(num=1, k-1) in our convention.
    max_k drops rotations R_k with k > max_k (approximate QFT)."""
    g: list[dict] = []
    for j in range(n):
        g.append(H(j))
        for m in range(j + 1, n):
            k = m - j + 1                              # R_k, controlled by qubit m
            if max_k is None or k <= max_k:
                g.append(P(j, 1, k - 1, m))
    if swaps:
        for j in range(n // 2):
            q, r = j, n - 1 - j
            g += [X(r, q), X(q, r), X(r, q)]
    if inverse:
        g = [dict(gate, num=-gate["num"]) if gate["kind"] == "P" else gate
             for gate in reversed(g)]
    return g


def qft(n: int, swaps: bool = True, max_k: int | None = None,
        inverse: bool = False, measure: bool = False) -> CircuitDAG:
    """QFT on n qubits (wire 0 is the most significant bit). With measure=True
    every qubit is measured in Z at the end: the setting where measuring
    controls early (Semi-Classical QFT) applies."""
    g = _qft(n, swaps, max_k, inverse)
    if measure:
        g += [M(w, "Z") for w in range(n)]
    return to_dag(g, n_inputs=n)