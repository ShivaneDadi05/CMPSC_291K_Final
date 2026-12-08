"""
Graph neural network policy for the compiler environment.

Input: an Obs from encode.py (nodes = gates, typed edges = wires and classical
conditions, a context vector for the machine, and a legality mask).
Output: one logit per (node, move), one STOP logit, and a state value.

Batching: several observations are merged into one big disconnected graph
(node indices offset per graph), so one forward pass handles a whole minibatch.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .dag import KINDS
from .encode import CONTEXT_FEATURES, NODE_FEATURES
from .moves import MOVES

N_KIND, F, G, M = len(KINDS), len(NODE_FEATURES), len(CONTEXT_FEATURES), len(MOVES)
# wire edges have 4 role types (encode.py); we pass messages both ways along
# each edge, and both ways along classical (condition) edges: 4*2 + 2 types
N_EDGE_TYPES = 10
NEG = -1e9                      # logit of an illegal action


def _squash(x: np.ndarray) -> np.ndarray:
    """Features are raw counts and logs: compress large values."""
    return np.sign(x) * np.log1p(np.abs(x))


@dataclass
class Batch:
    feat: torch.Tensor          # [n_total, N_KIND + F]
    src: torch.Tensor           # [e_total]
    dst: torch.Tensor
    typ: torch.Tensor
    ctx: torch.Tensor           # [B, G]
    mask: torch.Tensor          # [n_total, M] bool
    graph: torch.Tensor         # [n_total] graph index of each node
    offset: torch.Tensor        # [B] first node row of each graph
    n_nodes: torch.Tensor       # [B]
    partner: torch.Tensor       # [n_total, M] related gate row for each move
    relation: torch.Tensor      # [n_total, M, 3] pair relation features

    def to(self, device):
        return Batch(*[getattr(self, k).to(device) for k in self.__dataclass_fields__])


def collate(obs_list) -> Batch:
    feat, src, dst, typ, ctx, mask, graph, offset, n_nodes, partner, relation = [], [], [], [], [], [], [], [], [], [], []
    off = 0
    for b, o in enumerate(obs_list):
        n = len(o.node_kind)
        onehot = np.zeros((n, N_KIND), dtype=np.float32)
        onehot[np.arange(n), o.node_kind] = 1.0
        feat.append(np.concatenate([onehot, _squash(o.node_feat)], axis=1))
        e, t, c = o.edges, o.edge_type, o.cond_edges
        src += [e[:, 0] + off, e[:, 1] + off, c[:, 0] + off, c[:, 1] + off]
        dst += [e[:, 1] + off, e[:, 0] + off, c[:, 1] + off, c[:, 0] + off]
        typ += [t, t + 4, np.full(len(c), 8), np.full(len(c), 9)]
        ctx.append(_squash(o.context))
        mask.append(o.mask)
        graph.append(np.full(n, b))
        offset.append(off)
        n_nodes.append(n)
        partner.append(o.partner + off)
        relation.append(o.relation)
        off += n
    cat = lambda xs, dt: torch.as_tensor(np.concatenate(xs).astype(dt))
    return Batch(cat(feat, np.float32), cat(src, np.int64), cat(dst, np.int64), cat(typ, np.int64),
                 torch.as_tensor(np.stack(ctx).astype(np.float32)), cat(mask, bool),
                 cat(graph, np.int64), torch.as_tensor(offset, dtype=torch.long),
                 torch.as_tensor(n_nodes, dtype=torch.long), cat(partner, np.int64),
                 cat(relation, np.float32))


def make_policy(architecture: str, width: int = 64, layers: int = 3,
                use_context: bool = True) -> nn.Module:
    if architecture == "gnn":
        return Policy(width, layers, use_context)
    if architecture == "pair":
        from .pair_policy import PairPolicy
        return PairPolicy(width, layers, use_context)
    raise ValueError(f"unknown policy architecture: {architecture}")


class Layer(nn.Module):
    """h_v <- ReLU( W_self h_v + sum over edge types t, neighbours u: W_t h_u )"""

    def __init__(self, d: int):
        super().__init__()
        self.self_ = nn.Linear(d, d)
        self.msg = nn.ModuleList(nn.Linear(d, d, bias=False) for _ in range(N_EDGE_TYPES))

    def forward(self, h, src, dst, typ):
        out = self.self_(h)
        for t, lin in enumerate(self.msg):
            sel = typ == t
            if sel.any():
                out = out.index_add(0, dst[sel], lin(h[src[sel]]))
        return torch.relu(out)


class Policy(nn.Module):
    def __init__(self, width: int = 64, layers: int = 3, use_context: bool = True):
        super().__init__()
        self.use_context = use_context           # False: ablation, the policy cannot see the machine
        self.inp = nn.Linear(N_KIND + F, width)
        self.ctx = nn.Linear(G, width)
        self.layers = nn.ModuleList(Layer(width) for _ in range(layers))
        head = lambda out: nn.Sequential(nn.Linear(2 * width, width), nn.ReLU(), nn.Linear(width, out))
        self.move_head, self.stop_head, self.value_head = head(M), head(1), head(1)

    def forward(self, b: Batch):
        """Returns node_logits [n_total, M] (illegal = NEG), stop_logits [B], values [B]."""
        ctx = b.ctx if self.use_context else torch.zeros_like(b.ctx)
        c = torch.relu(self.ctx(ctx))                              # [B, d]
        h = torch.relu(self.inp(b.feat)) + c[b.graph]
        for layer in self.layers:
            h = layer(h, b.src, b.dst, b.typ)
        node_logits = self.move_head(torch.cat([h, c[b.graph]], 1)).masked_fill(~b.mask, NEG)
        B = b.ctx.shape[0]
        pooled = torch.zeros(B, h.shape[1], device=h.device).index_add(0, b.graph, h)
        pooled = torch.cat([pooled / b.n_nodes.unsqueeze(1).clamp(min=1), c], 1)
        return node_logits, self.stop_head(pooled).squeeze(1), self.value_head(pooled).squeeze(1)


# ---------- the action distribution over a batch of graphs ----------
# Action index within one graph: row * M + move, or n_nodes * M for STOP.

def log_probs_and_entropy(node_logits, stop_logits, b: Batch, actions):
    """log pi(a|s) of the given actions and the entropy, per graph."""
    B = stop_logits.shape[0]
    flat = node_logits.reshape(-1)                                  # [n_total * M]
    g = b.graph.repeat_interleave(M)
    mx = stop_logits.detach().clone().scatter_reduce(0, g, flat.detach(), "amax", include_self=True)
    s = torch.exp(stop_logits - mx).index_add(0, g, torch.exp(flat - mx[g]))
    logZ = mx + torch.log(s)
    lp_flat, lp_stop = flat - logZ[g], stop_logits - logZ
    p_flat = torch.exp(lp_flat)
    ent = -(torch.exp(lp_stop) * lp_stop).index_add(0, g, p_flat * lp_flat.clamp(min=-50))
    is_stop = actions == b.n_nodes * M
    idx = (b.offset * M + actions).clamp(max=flat.shape[0] - 1)
    logp = torch.where(is_stop, lp_stop, lp_flat[idx])
    return logp, ent


@torch.no_grad()
def act(policy: Policy, obs, greedy: bool = False):
    """One observation -> (action index, log prob, value). Used by the workers."""
    b = collate([obs])
    node_logits, stop_logits, value = policy(b)
    logits = torch.cat([node_logits.reshape(-1), stop_logits])
    dist = torch.distributions.Categorical(logits=logits)
    a = logits.argmax() if greedy else dist.sample()
    return int(a), float(dist.log_prob(a)), float(value[0])


def to_env_action(a: int, obs):
    """Action index -> what env.step_index expects: (row, move) or None for STOP."""
    return None if a == len(obs.node_kind) * M else divmod(a, M)
