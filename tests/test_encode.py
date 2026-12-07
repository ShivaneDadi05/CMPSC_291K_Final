import random

import numpy as np
import pytest

from ..circuits import fanout, gidney_adder, qft, textbook_adder
from ..encode import CONTEXT_FEATURES, NODE_FEATURES
from ..env import STOP, CompilerEnv
from ..moves import MOVES

CIRCUITS = [lambda: textbook_adder(3), lambda: gidney_adder(3), lambda: fanout(3),
            lambda: qft(4, swaps=False), lambda: qft(3, swaps=False, measure=True)]


@pytest.mark.parametrize("make", CIRCUITS)
def test_shapes_and_graph_structure(make):
    env = CompilerEnv([make], seed=0)
    env.reset()
    o, dag = env.observe(), env.state.dag
    n = len(dag.nodes)
    assert o.node_ids.shape == o.node_kind.shape == (n,)
    assert o.node_feat.shape == (n, len(NODE_FEATURES)) and np.isfinite(o.node_feat).all()
    assert o.context.shape == (len(CONTEXT_FEATURES),) and np.isfinite(o.context).all()
    assert o.mask.shape == (n, len(MOVES)) and o.moves == tuple(m.name for m in MOVES)
    assert sorted(o.node_ids.tolist()) == sorted(dag.nodes)
    # one edge per link on every wire, always pointing forward in row order
    assert len(o.edges) == sum(len(dag.wire_nodes(w)) - 1 for w in dag.head if dag.wire_nodes(w))
    assert (o.edges[:, 0] < o.edges[:, 1]).all() and set(o.edge_type.tolist()) <= {0, 1, 2, 3}
    n_cond = sum(len({m for t in nd.cond for m in t}) for nd in dag.nodes.values() if nd.cond)
    assert len(o.cond_edges) == n_cond
    for m_row, g_row in o.cond_edges:
        assert dag.nodes[int(o.node_ids[m_row])].kind == "M" and m_row < g_row


@pytest.mark.parametrize("make", CIRCUITS)
def test_mask_matches_env_actions(make):
    env = CompilerEnv([make], seed=0)
    env.reset()
    o = env.observe()
    from_mask = {(m, int(o.node_ids[r])) for r, m in o.legal_actions()}
    assert from_mask == set(env.actions()) - {STOP}


def test_edge_types_encode_roles():
    env = CompilerEnv([lambda: fanout(2)], seed=0)
    env.reset()
    o, dag = env.observe(), env.state.dag
    for (a, b), t in zip(o.edges, o.edge_type):
        na, nb = dag.nodes[int(o.node_ids[a])], dag.nodes[int(o.node_ids[b])]
        shared = [w for w in na.wires if na.next[w] == int(o.node_ids[b])]
        assert any(t == 2 * (w == na.target) + (w == nb.target) for w in shared)


@pytest.mark.parametrize("make", CIRCUITS)
def test_random_masked_policy_plays_verified_episodes(make):
    """Every action taken from the mask is accepted, rewards telescope, and
    the final circuit is equivalent to the start."""
    rng = random.Random(0)
    env = CompilerEnv([make], seed=1, verify_at_end=True, max_steps=30)
    for _ in range(3):
        env.reset()
        c0 = env.state.cost["C"]
        o, total, done = env.observe(), 0.0, False
        while not done:
            acts = o.legal_actions()
            a = rng.choice(acts) if acts and rng.random() > 0.05 else None
            o, r, done = env.step_index(a)
            total += r
        assert abs(total - (np.log(c0) - np.log(env.state.cost["C"]))) < 1e-9


def test_illegal_action_is_rejected():
    env = CompilerEnv([lambda: fanout(3)], seed=0)
    env.reset()
    o = env.observe()
    r, m = np.argwhere(~o.mask)[0]
    with pytest.raises(ValueError):
        env.step_index((int(r), int(m)))


def test_same_seed_same_episode():
    def play(seed):
        rng = random.Random(7)
        env = CompilerEnv(CIRCUITS, seed=seed)
        env.reset()
        o, hist, done = env.observe(), [], False
        while not done and len(hist) < 20:
            acts = o.legal_actions()
            a = rng.choice(acts) if acts else None
            o, r, done = env.step_index(a)
            hist.append((a, round(r, 12)))
        return hist, env.state.N, env.state.t_react
    assert play(5) == play(5)


def test_register_feature_marks_kick_back_nodes():
    env = CompilerEnv([lambda: qft(3, swaps=False)], seed=0)
    env.reset()
    o = env.observe()
    col = o.moves.index("kick_back")
    row = int(np.argwhere(o.mask[:, col])[0, 0])
    o, _, _ = env.step_index((row, col))
    reg_col = NODE_FEATURES.index("on_register")
    assert o.node_feat[:, reg_col].sum() > 0