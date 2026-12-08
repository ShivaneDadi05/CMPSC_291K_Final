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


def adder_gates(a: list, b: list, c: list, gidney: bool) -> list[dict]:
    """b <- a + b mod 2^m on given wires, little-endian (index 0 = least
    significant), a unchanged, every carry ancilla returned clean.
    c[0] must be None (no carry in); c[1..m-1] are fresh carry wires.
    a[m-1] may be None: a zero top addend bit (what phase kick back needs);
    the top position then only receives the last carry. All other a[i] must
    be wires. cond fields are indices into the returned list."""
    m = len(b)
    assert len(a) == len(c) == m and c[0] is None
    assert all(w is not None for w in a[:m - 1]), "only the top addend bit may be zero"
    assert m > 1 or a[0] is not None
    g: list[dict] = []
    # compute carries c_1 .. c_{m-1}
    for i in range(m - 1):
        if i > 0:
            g += [X(a[i], c[i]), X(b[i], c[i])]        # a_i ^= c_i, b_i ^= c_i
        g.append(INIT(c[i + 1]))
        g.append(X(c[i + 1], a[i], b[i], is_and=gidney))   # (a^c)(b^c)
        if i > 0:
            g.append(X(c[i + 1], c[i]))                # c_{i+1} = MAJ(a_i, b_i, c_i)
    # top bit: no carry out (mod 2^m)
    if m > 1:
        g.append(X(b[m - 1], c[m - 1]))
    if a[m - 1] is not None:
        g.append(X(b[m - 1], a[m - 1]))
    # uncompute carries from the top, writing sum bits on the way down
    for i in reversed(range(m - 1)):
        if i > 0:
            g.append(X(c[i + 1], c[i]))                # c_{i+1} back to (a^c)(b^c)
        if gidney:
            k = len(g)
            g.append(M(c[i + 1], "X"))
            g.append(P(b[i], 1, 0, a[i], cond=k))      # CZ(a_i^c_i, b_i^c_i) if outcome 1
        else:
            g.append(X(c[i + 1], a[i], b[i]))          # unitary uncompute
            g.append(RELEASE(c[i + 1]))
        if i > 0:
            g.append(X(a[i], c[i]))                    # restore a_i
        g.append(X(b[i], a[i]))                        # b_i = a_i ^ b_i ^ c_i
    return g


def _adder(n: int, gidney: bool) -> list[dict]:
    a, b, c = adder_wires(n)
    return adder_gates(a, b, c, gidney)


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
    controls early (Griffiths-Niu) applies."""
    g = _qft(n, swaps, max_k, inverse)
    if measure:
        g += [M(w, "Z") for w in range(n)]
    return to_dag(g, n_inputs=n)


# ---------- fanout (synthetic testbed for share controls) ----------

def fanout(k: int) -> CircuitDAG:
    """k Toffolis on the same controls (wires 0, 1) onto k different targets
    (wires 2..k+1), with a CNOT from wire 0 onto a spare wire between them.
    The shape of a multi-target controlled operation. Sharing the controls is
    uphill on its own, so greedy never takes it."""
    gates = []
    for j in range(k):
        gates += [X(2 + j, 0, 1), X(2 + k, 0)]
    return to_dag(gates, n_inputs=3 + k)


# ---------- table lookup (evaluation-only testbed for share controls) ----------

LOOKUP_TABLES = {                       # four words per width, every word has >= 2 set bits
    4: (0b1011, 0b0110, 0b1101, 0b0111),
    6: (0b101101, 0b011011, 0b110110, 0b011101),
    8: (0b10110110, 0b01101101, 0b11011011, 0b01110110),
}


def _word_bits(word: int, w: int) -> list[int]:
    """Data wires (2..w+1, wire 2 = most significant bit) set in a word."""
    return [2 + j for j in range(w) if (word >> (w - 1 - j)) & 1]


def lookup(w: int, table: tuple | None = None) -> CircuitDAG:
    """|x>|d> -> |x>|d XOR table[x]> for a 2-bit address x = 2*q0 + q1 (wires
    0, 1) and a w-bit word on wires 2..w+1, written naively: for each address,
    X gates select it, then one Toffoli on (q0, q1) per set bit of the word.
    Each entry is a fanout block, so Share controls applies inside an entry.
    The shape of table lookup / LCU SELECT before unary iteration."""
    table = table or LOOKUP_TABLES[w]
    gates = []
    for x, word in enumerate(table):
        neg = [q for q in (0, 1) if not (x >> (1 - q)) & 1]
        gates += [X(q) for q in neg]
        gates += [X(t, 0, 1) for t in _word_bits(word, w)]
        gates += [X(q) for q in neg]
    return to_dag(gates, n_inputs=2 + w)


def unary_lookup(w: int, table: tuple | None = None) -> CircuitDAG:
    """The same lookup by unary iteration (Babbush et al. 2018, Sec. III A-C),
    without an outer control: one AND per address pair. t = (not q0)(not q1)
    selects x = 0; a CNOT from (not q0) turns it into (not q0) q1, selecting
    x = 1; likewise for x = 2, 3. Two Toffolis to compute, two to uncompute
    (written unitarily here; Lower to AND and Slide give the published form)."""
    table = table or LOOKUP_TABLES[w]
    gates = []
    for half in (0, 1):
        t = 2 + w + half
        flip0 = [X(0)] if half == 0 else []          # control on q0 = half
        gates += flip0 + [X(1), INIT(t), X(t, 0, 1)]  # t = [q0 = half][q1 = 0]
        gates += [X(d, t) for d in _word_bits(table[2 * half], w)]
        gates += [X(t, 0)]                            # t = [q0 = half][q1 = 1]
        gates += [X(d, t) for d in _word_bits(table[2 * half + 1], w)]
        gates += [X(1), X(t, 0, 1), RELEASE(t)] + flip0
    return to_dag(gates, n_inputs=2 + w)


# ---------- phase-gradient register (kick back) ----------

def gradient_prep(wires: list[int]) -> list[dict]:
    """|Phi_b> = 2^{-b/2} sum_y exp(-2 pi i y / 2^b)|y>, wires little-endian.
    It is a product state: bit p (weight 2^p) is H|0> then the phase
    exp(-2 pi i 2^p / 2^b) = P(num=-1, k=b-1-p). Adding k to the register
    multiplies it by exp(+2 pi i k / 2^b) (Nam, Su, Maslov 2020)."""
    b = len(wires)
    g: list[dict] = []
    for p_, w in enumerate(wires):
        g += [INIT(w), H(w), P(w, -1, b - 1 - p_)]
    return g


# ---------- controlled adders for kick back (no AND-of-addend ancillas) ----------
# Both compute b <- b + q*a mod 2^len(b), little-endian, a and q unchanged.
# a[len(b)-1] may be None (zero top addend bit). Only the gates that write the
# sum need the control: carries are computed from a itself and uncomputed.

def ctrl_adder_mid(q: int, a: list, b: list, c: list) -> list[dict]:
    """Gidney's ripple (temporary-AND carries, measured uncompute), with each
    sum bit written by a Toffoli from q. One carry ancilla per position
    (c[0] is None, c[1..] fresh). Per addend bit: one AND and one Toffoli.
    This is the shape of Gidney 2018's controlled adder."""
    m = len(b)
    assert len(a) == len(c) == m and c[0] is None and all(w is not None for w in a[:m - 1])
    g: list[dict] = []
    for i in range(m - 1):
        if i > 0:
            g += [X(a[i], c[i]), X(b[i], c[i])]
        g += [INIT(c[i + 1]), X(c[i + 1], a[i], b[i], is_and=True)]
        if i > 0:
            g.append(X(c[i + 1], c[i]))
    if m > 1:
        g.append(X(b[m - 1], q, c[m - 1]))             # top: b ^= q c
    if a[m - 1] is not None:
        g.append(X(b[m - 1], q, a[m - 1]))             # top: b ^= q a
    for i in reversed(range(m - 1)):
        if i > 0:
            g.append(X(c[i + 1], c[i]))
        k = len(g)
        g += [M(c[i + 1], "X"), P(b[i], 1, 0, a[i], cond=k)]
        if i > 0:
            g.append(X(b[i], c[i]))                    # b_i back to its input value
        g.append(X(b[i], q, a[i]))                     # b_i ^= q (a_i ^ c_i)
        if i > 0:
            g.append(X(a[i], c[i]))                    # restore a_i
    return g


def ctrl_adder_lean(q: int, a: list, b: list, z: int) -> list[dict]:
    """Cuccaro et al. 2004 ripple (carries kept in place on the addend wires,
    one ancilla z for the carry in), with each sum bit written by a Toffoli
    from q. Per addend bit: three Toffolis, no carry ancillas."""
    m = len(b)
    assert len(a) == m and all(w is not None for w in a[:m - 1])
    top_real = a[m - 1] is not None
    cw = [z] + [a[i] for i in range(m - 1)]            # wire holding carry c_i
    g: list[dict] = [INIT(z)]
    for i in range(m - 1):                             # MAJ: a_i <- c_{i+1}
        g += [X(b[i], a[i]), X(cw[i], a[i]), X(a[i], cw[i], b[i])]
    t = m - 1
    if top_real:                                       # b_t ^= q (a_t ^ c_t)
        g += [X(a[t], cw[t]), X(b[t], q, a[t]), X(a[t], cw[t])]
    else:                                              # b_t ^= q c_t
        g.append(X(b[t], q, cw[t]))
    for i in reversed(range(m - 1)):
        g.append(X(a[i], cw[i], b[i]))                 # a_i restored; cw_i = a_i ^ c_i
        g.append(X(b[i], a[i]))                        # b_i restored
        g.append(X(b[i], q, cw[i]))                    # b_i ^= q (a_i ^ c_i)
        g.append(X(cw[i], a[i]))                       # c_i restored
    g.append(RELEASE(z))
    return g