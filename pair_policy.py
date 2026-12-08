"""Action-centered MLP with explicit related-gate features.

Node embeddings use fixed one-hop summaries. Each legal rewrite is then scored
from its site, the related gate supplied by encode.py, the pooled circuit, and
the machine context. Unlike a GNN, there are no learned graph propagation steps.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .policy import Batch, F, G, M, NEG, N_EDGE_TYPES, N_KIND


class PairPolicy(nn.Module):
    def __init__(self, width: int = 288, layers: int = 4, use_context: bool = True):
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be at least 1")
        self.use_context = use_context
        raw = N_KIND + F
        blocks = [nn.Linear((N_EDGE_TYPES + 1) * raw + N_EDGE_TYPES, width), nn.ReLU()]
        for _ in range(layers - 1):
            blocks += [nn.Linear(width, width), nn.ReLU()]
        self.node_mlp = nn.Sequential(*blocks)
        self.context_mlp = nn.Sequential(nn.Linear(G, width), nn.ReLU())
        self.move_embedding = nn.Embedding(M, 32)
        self.action_head = nn.Sequential(nn.Linear(4 * width + 4 + 32, width), nn.ReLU(), nn.Linear(width, 1))
        state_head = lambda: nn.Sequential(nn.Linear(2 * width + 1, width), nn.ReLU(), nn.Linear(width, 1))
        self.stop_head = state_head()
        self.value_head = state_head()

    def forward(self, b: Batch):
        h = self.node_mlp(self.local_features(b))
        n = b.n_nodes.unsqueeze(1).clamp(min=1)
        pooled = h.new_zeros((b.ctx.shape[0], h.shape[1])).index_add(0, b.graph, h) / n
        count = torch.log1p(b.n_nodes.to(h.dtype)).unsqueeze(1)
        ctx = b.ctx if self.use_context else torch.zeros_like(b.ctx)
        c = self.context_mlp(ctx)
        state = torch.cat((pooled, c, count), dim=1)
        move = self.move_embedding(torch.arange(M, device=h.device))[None].expand(len(h), -1, -1)
        action = torch.cat((h[:, None, :].expand(-1, M, -1), h[b.partner],
                            pooled[b.graph, None, :].expand(-1, M, -1),
                            c[b.graph, None, :].expand(-1, M, -1),
                            count[b.graph, None, :].expand(-1, M, -1),
                            b.relation, move), dim=2)
        logits = self.action_head(action).squeeze(2).masked_fill(~b.mask, NEG)
        return logits, self.stop_head(state).squeeze(1), self.value_head(state).squeeze(1)

    @staticmethod
    def local_features(b: Batch):
        n, d = b.feat.shape
        summaries, counts = [], []
        for edge_type in range(N_EDGE_TYPES):
            selected = b.typ == edge_type
            dst, src = b.dst[selected], b.src[selected]
            count = b.feat.new_zeros((n, 1)).index_add(0, dst, b.feat.new_ones((len(dst), 1)))
            total = b.feat.new_zeros((n, d)).index_add(0, dst, b.feat[src])
            summaries.append(total / count.clamp(min=1))
            counts.append(torch.log1p(count))
        return torch.cat([b.feat, *summaries, *counts], dim=1)
