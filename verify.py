"""
state-vector sim to ensure circuit equivalence across rewrites

Main reference for the circuit equivalence checking: https://arxiv.org/html/2204.09033v2#S4

We need to be careful about extending this equivalence beyond preserving unitarity
because measurements make the picture a little tricky.

Fix a record m of all measurement outcomes. Following only that branch, every step is 
linear (gates are matrices, INIT appends |0>, a measurement with afixed outcome 
o is <o| or <o|H), so the branch is one linear map K_m.

Outputs are the outcomes of measurements on input wires; group branches by that output record b. 
Circuit B is equivalent to circuit A if, for every b,all branches of both circuits with output 
record b are proportional to one operator, with constants that do not depend on the input state, 
and the total probability of b is the same in both circuits. With no output measurements
this reduces to K_m = alpha_m U for every m.

The check is numerical: random input states, all outcome records enumerated. The proportionality 
constants are compared across inputs; that comparison is what catches a missing or wrong fixup 
(a sign that differs between inputs).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .dag import CircuitDAG, cond_eval

H2 = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)


class BranchError(Exception):
    """A branch did something illegal: dirty clean-release, AND onto |1>, ..."""


@dataclass
class Result:
    ok: bool
    reason: str = ""

    def __bool__(self) -> bool:
        return self.ok


# ---------- simulating one branch ----------

class _State:
    """State vector as a tensor with one axis per live wire."""

    def __init__(self, psi: np.ndarray, wires: list[int]):
        self.t = psi.reshape((2,) * len(wires)).astype(complex).copy()
        self.wires = list(wires)

    def ax(self, w: int) -> int:
        return self.wires.index(w)

    def norm(self) -> float:
        return float(np.linalg.norm(self.t))

    def component_norm(self, w: int, bit: int) -> float:
        return float(np.linalg.norm(np.take(self.t, bit, axis=self.ax(w))))

    def x(self, target: int, controls: tuple[int, ...]) -> None:
        sel = [slice(None)] * self.t.ndim
        for c in controls:
            sel[self.ax(c)] = 1
        sel = tuple(sel)
        a_t = self.ax(target)
        t_in_sub = a_t - sum(1 for c in controls if self.ax(c) < a_t)
        self.t[sel] = np.flip(self.t[sel], axis=t_in_sub).copy()

    def phase(self, target: int, controls: tuple[int, ...], angle: float) -> None:
        sel = [slice(None)] * self.t.ndim
        for w in (*controls, target):
            sel[self.ax(w)] = 1
        self.t[tuple(sel)] *= np.exp(1j * angle)

    def h(self, w: int) -> None:
        a = self.ax(w)
        self.t = np.moveaxis(np.tensordot(H2, self.t, axes=([1], [a])), 0, a)

    def init(self, w: int) -> None:
        self.t = np.stack([self.t, np.zeros_like(self.t)], axis=-1)
        self.wires.append(w)

    def project(self, w: int, bit: int) -> None:
        a = self.ax(w)
        self.t = np.take(self.t, bit, axis=a)
        self.wires.pop(a)

    def vector(self, order: list[int]) -> np.ndarray:
        return np.transpose(self.t, [self.ax(w) for w in order]).reshape(-1)


def run_branch(gates: list[dict], inputs: list[int], psi: np.ndarray,
               record: tuple[int, ...], tol: float = 1e-9):
    """Follow one branch. record[i] is the outcome of the i-th M in gate order.
    Returns (unnormalized final vector over surviving input wires,
             output record as a sorted tuple of (wire, bit))."""
    st = _State(psi, inputs)
    outcome: dict[int, int] = {}          # gate index -> bit
    outputs: list[tuple[int, int]] = []
    next_m = 0
    for i, g in enumerate(gates):
        kind, tgt, ctrls = g["kind"], g["target"], tuple(g.get("controls", ()))
        cond = g.get("cond")
        if isinstance(cond, int):                 # shorthand in hand-written gate lists
            cond = ((cond,),)
        if not cond_eval(cond, outcome):
            continue
        scale = tol * max(st.norm(), 1.0)
        if kind == "INIT":
            st.init(tgt)
        elif kind == "X":
            if g.get("is_and") and st.component_norm(tgt, 1) > scale:
                raise BranchError(f"gate {i}: AND onto a target that is not |0>")
            st.x(tgt, ctrls)
        elif kind == "P":
            st.phase(tgt, ctrls, np.pi * g.get("num", 1) / 2 ** g.get("k", 0))
        elif kind == "H":
            st.h(tgt)
        elif kind == "M":
            if g.get("basis", "Z") == "X":
                st.h(tgt)
            bit = record[next_m]
            next_m += 1
            outcome[i] = bit
            st.project(tgt, bit)
            if tgt in inputs:
                outputs.append((tgt, bit))
        elif kind == "RELEASE":
            if not g.get("clean"):
                raise BranchError(f"gate {i}: release of a wire not marked clean")
            if st.component_norm(tgt, 1) > scale:
                raise BranchError(f"gate {i}: wire {tgt} released but not in |0>")
            st.project(tgt, 0)
        else:
            raise ValueError(f"unknown gate kind {kind}")
    leftover = [w for w in st.wires if w not in inputs]
    if leftover:
        raise BranchError(f"ancilla wires {leftover} never released or measured")
    survivors = [w for w in inputs if w in st.wires]
    return st.vector(survivors), tuple(sorted(outputs)), tuple(survivors)


def n_measurements(gates: list[dict]) -> int:
    return sum(1 for g in gates if g["kind"] == "M")


def all_records(gates: list[dict]):
    return list(itertools.product((0, 1), repeat=n_measurements(gates)))


def branches(gates: list[dict], inputs: list[int], psi: np.ndarray, tol: float = 1e-9,
             records=None):
    """Branches for the given records (all of them by default):
    list of (record, vector, output_record, surviving_wires)."""
    if records is None:
        records = all_records(gates)
    out = []
    for record in records:
        vec, b, surv = run_branch(gates, inputs, psi, record, tol)
        out.append((record, vec, b, surv))
    return out


# ---------- equivalence ----------

def _gates(c) -> tuple[list[dict], list[int]]:
    if isinstance(c, CircuitDAG):
        return c.to_gates(), list(c.inputs)
    gates, inputs = c
    return gates, list(inputs)


def equivalent(a, b, trials: int = 4, seed: int = 0, tol: float = 1e-8,
               basis_inputs: bool = False, max_records: int = 1024,
               samples: int = 64) -> Result:
    """Is circuit b equivalent to circuit a? Each is a CircuitDAG or a pair
    (gate_list, input_wires). See the module docstring for the definition.
    basis_inputs=True uses random computational basis states (for testing the
    checker itself); the default random superpositions are stronger.

    Circuit a is the reference and is always enumerated. If circuit b has more
    than max_records outcome records, `samples` random records are checked
    instead (the same ones for every input). Probabilities are then not summed:
    if every branch is proportional to the reference, completeness
    (sum_m K_m^dag K_m = I) forces them to be right. A wrong fixup breaks half
    of all records, so 64 samples miss it with probability 2**-64."""
    ga, ia = _gates(a)
    gb, ib = _gates(b)
    if ia != ib:
        return Result(False, f"different input wires {ia} vs {ib}")
    rng = np.random.default_rng(seed)
    dim = 2 ** len(ia)
    if 2 ** n_measurements(ga) > max_records:
        return Result(False, "reference circuit has too many measurements to enumerate")
    sampled = 2 ** n_measurements(gb) > max_records
    if sampled:
        k = n_measurements(gb)
        recs_b = [tuple(int(v) for v in rng.integers(0, 2, size=k)) for _ in range(samples)]
    else:
        recs_b = all_records(gb)
    ref_choice: dict = {}     # output record -> (circuit, record) used as reference
    alpha0: dict = {}         # (circuit, record) -> constant from the first trial

    for trial in range(trials):
        if basis_inputs:
            psi = np.zeros(dim, dtype=complex)
            psi[trial % dim if trial < dim else rng.integers(dim)] = 1
        else:
            psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
            psi /= np.linalg.norm(psi)
        try:
            br = {"a": branches(ga, ia, psi), "b": branches(gb, ib, psi, records=recs_b)}
        except BranchError as e:
            return Result(False, f"illegal branch: {e}")

        groups: dict = {}
        for name, lst in br.items():
            for record, vec, out, surv in lst:
                groups.setdefault(out, []).append((name, record, vec, surv))

        for out, members in groups.items():
            survs = {m[3] for m in members}
            if len(survs) > 1:
                return Result(False, f"outputs {out}: circuits end on different wires {survs}")
            wa = sum(np.linalg.norm(v) ** 2 for n, _, v, _ in members if n == "a")
            wb = sum(np.linalg.norm(v) ** 2 for n, _, v, _ in members if n == "b")
            if not sampled and abs(wa - wb) > tol:
                return Result(False, f"outputs {out}: probability {wb:.6f}, expected {wa:.6f}")
            if wa <= tol:
                if any(np.linalg.norm(v) > tol for n, _, v, _ in members if n == "b"):
                    return Result(False, f"outputs {out}: impossible in the reference "
                                         f"but reached by the rewrite")
                continue                     # outcome impossible in both circuits
            if out not in ref_choice:
                cands = [(np.linalg.norm(v), n, r) for n, r, v, _ in members if n == "a"]
                _, n, r = max(cands)
                ref_choice[out] = (n, r)
            rn, rr = ref_choice[out]
            ref = next(v for n, r, v, _ in members if (n, r) == (rn, rr))
            ref_sq = np.vdot(ref, ref).real
            if ref_sq <= tol ** 2:
                return Result(False, f"outputs {out}: reference branch vanished")
            for n, r, v, _ in members:
                alpha = np.vdot(ref, v) / ref_sq
                resid = np.linalg.norm(v - alpha * ref)
                if resid > tol * (1 + np.linalg.norm(v)):
                    return Result(False, f"circuit {n}, record {r}: branch is not "
                                         f"proportional to the target operator")
                key = (n, r)
                if key not in alpha0:
                    alpha0[key] = alpha
                elif abs(alpha - alpha0[key]) > 1e3 * tol:
                    return Result(False, f"circuit {n}, record {r}: constant depends on "
                                         f"the input ({alpha0[key]:.4f} vs {alpha:.4f}); "
                                         f"a fixup is missing or wrong")
    return Result(True)
