import pytest

from ..circuits import H, INIT, P, RELEASE, X, adder_wires, textbook_adder, to_dag
from ..moves import LowerToAnd
from ..verify import equivalent

LTA = LowerToAnd()


def toffolis(dag):
    return [nid for nid, n in dag.nodes.items() if n.kind == "X" and len(n.controls) == 2]


@pytest.mark.parametrize("n", [2, 3, 4])
def test_sites_are_exactly_the_compute_toffolis(n):
    """Each carry has a compute Toffoli (target fresh) and an uncompute
    Toffoli (target holds a value). Only the first kind is a site."""
    dag = textbook_adder(n)
    _, _, c = adder_wires(n)
    computes = {dag.wire_nodes(c[i])[1] for i in range(1, n)}
    assert set(LTA.sites(dag)) == computes
    assert len(toffolis(dag)) == 2 * len(computes)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_each_site_preserves_the_circuit(n):
    dag = textbook_adder(n)
    for site in LTA.sites(dag):
        new = LTA.apply(dag, site)
        new.validate()
        assert new.nodes[site].is_and
        assert equivalent(dag, new)


def test_apply_all_sites_in_sequence():
    dag = textbook_adder(4)
    cur = dag
    while LTA.sites(cur):
        cur = LTA.apply(cur, LTA.sites(cur)[0])
    assert sum(cur.nodes[t].is_and for t in toffolis(cur)) == 3
    assert equivalent(dag, cur)


def test_apply_does_not_touch_its_argument():
    dag = textbook_adder(3)
    site = LTA.sites(dag)[0]
    LTA.apply(dag, site)
    assert not dag.nodes[site].is_and


# x = 0, y = 1, s = 2; ancilla t = 3
def _with_prefix(prefix):
    gates = [INIT(3), *prefix, X(3, 0, 1), X(2, 3), X(3, 0, 1), RELEASE(3)]
    return to_dag(gates, n_inputs=3)


def test_general_precondition_passes_z_type_gates():
    """A control on t and a phase on t leave |0> alone, so the Toffoli
    after them still has a |0> target."""
    dag = _with_prefix([X(2, 3), P(3, 1, 2)])
    first = min(toffolis(dag), key=lambda nid: dag.topological_order().index(nid))
    assert first in LTA.sites(dag)
    assert equivalent(dag, LTA.apply(dag, first))


@pytest.mark.parametrize("prefix", [[X(3)], [H(3)], [X(3, 0)]])
def test_not_a_site_when_target_may_not_be_zero(prefix):
    dag = _with_prefix(prefix)
    assert LTA.sites(dag) == []


def test_illegal_site_is_refused():
    dag = textbook_adder(3)
    uncompute = [t for t in toffolis(dag) if t not in LTA.sites(dag)][0]
    with pytest.raises(ValueError):
        LTA.apply(dag, uncompute)


# ================= Slide =================

import random

from ..circuits import M, gidney_adder, qft
from ..moves import MOVES, ShareControls, Slide
from ..passes import insert_mx_at_clean_releases

SL, SC = Slide(), ShareControls()


def prepared_adder(n):
    return insert_mx_at_clean_releases(textbook_adder(n))


def test_insert_pass_is_harmless_and_idempotent():
    dag = textbook_adder(3)
    once = insert_mx_at_clean_releases(dag)
    assert equivalent(dag, once)
    assert sum(n.kind == "M" for n in once.nodes.values()) == 2
    twice = insert_mx_at_clean_releases(once)
    assert len(twice.nodes) == len(once.nodes)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_every_single_slide_preserves_the_adder(n):
    ref = textbook_adder(n)
    dag = prepared_adder(n)
    for site in SL.sites(dag):
        new = SL.apply(dag, site)
        new.validate()
        assert equivalent(ref, new)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_moves_reach_gidneys_adder(n):
    """Lower every compute Toffoli, slide every ancilla measurement once:
    exactly Gidney 2018, with 4(n-1) T."""
    ref = textbook_adder(n)
    dag = prepared_adder(n)
    while LTA.sites(dag):
        dag = LTA.apply(dag, LTA.sites(dag)[0])
    for m in [nid for nid, nd in dag.nodes.items() if nd.kind == "M"]:
        dag = SL.apply(dag, m)
    tofs = [nd for nd in dag.nodes.values() if nd.kind == "X" and len(nd.controls) == 2]
    assert len(tofs) == n - 1 and all(nd.is_and for nd in tofs)
    t_count = 4 * len(tofs)
    assert t_count == 4 * (n - 1)
    fixups = [nd for nd in dag.nodes.values() if nd.cond is not None]
    assert len(fixups) == n - 1 and all(nd.kind == "P" and nd.k == 0 for nd in fixups)
    assert equivalent(ref, dag)
    assert equivalent(gidney_adder(n), dag)


def test_second_slide_is_measure_early():
    """After measure-away, the next gate back on carry c_2 is CNOT c_1 -> c_2;
    sliding past it adds a Z on c_1. Then c_2's earlier use as a control blocks."""
    n = 3
    ref = textbook_adder(n)
    dag = prepared_adder(n)
    _, _, c = adder_wires(n)
    m = dag.nodes[dag.tail[c[2]]]
    mid = dag.tail[c[2]]
    dag = SL.apply(dag, mid)                    # past the uncompute Toffoli
    dag = SL.apply(dag, mid)                    # past CNOT c_1 -> c_2
    zs = [nd for nd in dag.nodes.values() if nd.cond and nd.kind == "P" and not nd.controls]
    assert len(zs) == 1 and zs[0].target == c[1]
    assert equivalent(ref, dag)
    assert not SL.legal(dag, mid)               # c_2 was used as a control: blocked


@pytest.mark.parametrize("n", [2, 3, 4])
def test_measure_control_early_on_measured_qft(n):
    """Slide every output measurement as far as it goes, in random order."""
    ref = qft(n, swaps=False, measure=True)
    rng = random.Random(n)
    dag = ref
    for _ in range(200):
        sites = SL.sites(dag)
        if not sites:
            break
        dag = SL.apply(dag, rng.choice(sites))
        dag.validate()
    assert not SL.sites(dag)
    assert equivalent(ref, dag)
    controlled = [nd for nd in dag.nodes.values() if nd.kind == "P" and nd.controls]
    assert controlled == []                     # every controlled rotation became classical


def test_slide_refuses_non_measurements():
    dag = prepared_adder(3)
    gate = next(nid for nid, nd in dag.nodes.items() if nd.kind == "X")
    with pytest.raises(ValueError):
        SL.apply(dag, gate)


# ================= Share controls =================

def fanout(k):
    """k Toffolis on the same controls x=0, y=1 onto targets 2..k+1, with an
    unrelated CNOT on x in between (a Z-type use that does not block)."""
    gates = []
    for j in range(k):
        gates.append(X(2 + j, 0, 1))
        gates.append(X(2 + k, 0))
    return to_dag(gates, n_inputs=3 + k)


def test_share_controls_preserves_the_circuit():
    ref = fanout(2)
    assert SC.sites(ref)
    new = SC.apply(ref, SC.sites(ref)[0])
    new.validate()
    assert equivalent(ref, new)


def test_share_then_lower_then_slide():
    """The intended sequence: 14 T -> one AND (4 T) and a measured uncompute."""
    ref = fanout(2)
    dag = insert_mx_at_clean_releases(SC.apply(ref, SC.sites(ref)[0]))
    dag = LTA.apply(dag, LTA.sites(dag)[0])
    m = next(nid for nid, nd in dag.nodes.items() if nd.kind == "M")
    dag = SL.apply(dag, m)
    tofs = [nd for nd in dag.nodes.values() if nd.kind == "X" and len(nd.controls) == 2]
    assert len(tofs) == 1 and tofs[0].is_and
    assert equivalent(ref, dag)


def test_share_blocked_by_flipped_control():
    gates = [X(2, 0, 1), X(0), X(3, 0, 1)]
    assert SC.sites(to_dag(gates, n_inputs=4)) == []


def test_share_ignores_same_target_and_different_controls():
    assert SC.sites(to_dag([X(2, 0, 1), X(2, 0, 1)], 3)) == []       # that is a cancel
    assert SC.sites(to_dag([X(3, 0, 1), X(4, 0, 2)], 5)) == []


# ================= All moves together =================

@pytest.mark.parametrize("seed", range(12))
def test_random_move_sequences(seed):
    """Random legal moves from all three, with the insertion pass after each
    step as the environment will run it. Catches interactions between moves."""
    rng = random.Random(seed)
    ref = textbook_adder(3) if seed % 2 == 0 else fanout(3)
    dag = insert_mx_at_clean_releases(ref)
    for _ in range(25):
        actions = [(mv, s) for mv in MOVES for s in mv.sites(dag)]
        if not actions:
            break
        mv, s = rng.choice(actions)
        dag = insert_mx_at_clean_releases(mv.apply(dag, s))
        dag.validate()
    assert equivalent(ref, dag)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
@pytest.mark.parametrize("seed", range(4))
def test_share_controls_always_terminates(k, seed):
    """Sharing in any order must run out (it used to loop forever)."""
    rng = random.Random(seed)
    ref = fanout(k)
    dag = ref
    for _ in range(4 * k):
        sites = SC.sites(dag)
        if not sites:
            break
        dag = insert_mx_at_clean_releases(SC.apply(dag, rng.choice(sites)))
        dag.validate()
    assert not SC.sites(dag), f"still shareable after {4 * k} steps"
    assert equivalent(ref, dag)


@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_extending_groups_everything_into_one_register(k):
    """Grouping is a choice: preferring 'extend' puts all k Toffolis on {x, y}
    on one ancilla (one compute, one uncompute); pairing makes several."""
    ref = fanout(k)
    dag = ref
    while SC.sites(dag):
        sites = SC.sites(dag)
        ext = [s for s in sites if SC._mode(dag, s)[0] == "extend"]
        dag = insert_mx_at_clean_releases(SC.apply(dag, (ext or sites)[0]))
    tofs = [nd for nd in dag.nodes.values() if nd.kind == "X" and len(nd.controls) == 2]
    assert len(tofs) == 2
    assert equivalent(ref, dag)


def test_extend_case_is_equivalent():
    ref = fanout(3)
    dag = insert_mx_at_clean_releases(SC.apply(ref, SC.sites(ref)[0]))
    ext = [s for s in SC.sites(dag) if SC._mode(dag, s)[0] == "extend"]
    assert ext
    new = SC.apply(dag, ext[0])
    new.validate()
    assert equivalent(ref, new)


def test_no_share_sites_on_the_adder():
    """Every adder Toffoli computes or uncomputes a carry, so none is free."""
    for n in (3, 4, 5):
        assert SC.sites(insert_mx_at_clean_releases(textbook_adder(n))) == []