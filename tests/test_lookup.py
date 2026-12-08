"""Table lookup testbed: the naive circuit, the unary-iteration reference and
the benchmark's reference scan."""
import itertools

import pytest

from ..benchmark import _lookup_candidates, build, literature
from ..circuits import LOOKUP_TABLES, lookup, unary_lookup
from ..cost import analyse
from ..env import prepare
from ..verify import equivalent


def classical(dag, bits):
    """Run a circuit of (multi-)controlled X gates on a bit string."""
    val = dict(enumerate(bits))
    for g in dag.to_gates():
        if g["kind"] == "INIT":
            val[g["target"]] = 0
        elif g["kind"] == "X":
            if all(val[c] for c in g.get("controls", ())):
                val[g["target"]] ^= 1
        elif g["kind"] == "RELEASE":
            assert val[g["target"]] == 0
        else:
            raise AssertionError(g["kind"])
    return [val[i] for i in range(len(bits))]


@pytest.mark.parametrize("w", sorted(LOOKUP_TABLES))
@pytest.mark.parametrize("build_fn", [lookup, unary_lookup])
def test_truth_table(w, build_fn):
    dag = build_fn(w)
    for x, d in itertools.product(range(4), (0, 2 ** w - 1, 0b1010 % 2 ** w)):
        bits = [x >> 1, x & 1] + [(d >> (w - 1 - j)) & 1 for j in range(w)]
        out = classical(dag, bits)
        got = int("".join(map(str, out[2:])), 2)
        assert out[:2] == bits[:2] and got == d ^ LOOKUP_TABLES[w][x]


@pytest.mark.parametrize("w", sorted(LOOKUP_TABLES))
def test_references_are_equivalent_to_the_naive_circuit(w):
    ref = lookup(w)
    assert equivalent(ref, list(literature(f"lookup{w}").values())[0]).ok
    cands = _lookup_candidates(w)
    for d in cands[:: max(1, len(cands) // 8)] + [cands[-1]]:
        assert equivalent(ref, d).ok


@pytest.mark.parametrize("w", sorted(LOOKUP_TABLES))
def test_t_counts(w):
    """Naive: 4 T per Toffoli. Our moves: one AND per entry. Unary iteration: two ANDs."""
    naive = sum(bin(x).count("1") for x in LOOKUP_TABLES[w])
    assert analyse(prepare(lookup(w)), 0.8)["n_T"] == 4 * naive
    assert analyse(_lookup_candidates(w)[-1], 0.8)["n_T"] == 16
    assert analyse(list(literature(f"lookup{w}").values())[0], 0.8)["n_T"] == 8


def test_benchmark_rows():
    tasks = build(["lookup4"], spares=(4, 100), log=lambda *_: None)
    for t in tasks:
        lit = list(t["literature"].values())[0]
        assert t["held_out"] and t["greedy"] == 0.0
        assert 0 < t["best_known"] < lit          # big drop, but unary iteration is out of reach