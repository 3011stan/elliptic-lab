"""GNNs supervisionadas dirigidas (gcn, graphsage, gin), 2×128, ponta a ponta.

Treino full-batch sobre a união disjunta dos snapshots 1–34 (cada nó só vê o próprio snapshot),
perda só nos ids do orçamento, `pos_weight` do ajuste. Threshold e métricas de validação vêm
do modelo treinado no ajuste; o modelo final é retreinado em ajuste ∪ validação (corrige A2).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GINConv, SAGEConv

from elab.methods.base import Ctx, Fitted, Task, to_numpy, union
from elab.methods.contrastive import with_reverse
from elab.methods.downstream import select_threshold


class DirectedGNN(nn.Module):
    def __init__(self, kind: str, input_dim: int, hidden: int = 128) -> None:
        super().__init__()
        def conv(i, o):
            if kind == "gcn":
                return GCNConv(i, o, flow="source_to_target")
            if kind == "graphsage":
                return SAGEConv(i, o, flow="source_to_target")
            return GINConv(nn.Sequential(nn.Linear(i, o), nn.ReLU(), nn.Linear(o, o)), train_eps=True, flow="source_to_target")
        self.convs = nn.ModuleList([conv(input_dim, hidden), conv(hidden, hidden)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden), nn.LayerNorm(hidden)])
        self.head = nn.Linear(hidden, 1)

    def forward(self, x, edge_index):
        for c, n in zip(self.convs, self.norms):
            x = F.relu(n(c(x, edge_index)))
        return self.head(x).squeeze(-1)


class SupervisedGNN:
    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.name = kind

    def pretrain_spec(self, cfg):
        return None

    def _edges(self, edge_index, ctx):
        return with_reverse(edge_index) if ctx.cfg.get("reverse_edges") else edge_index

    def _train(self, x, ei, labels, idx, ctx, input_dim):
        torch.manual_seed(ctx.seed)
        model = DirectedGNN(self.kind, input_dim).to(x.device)
        target = labels[idx].float()
        positives = max(1, int(target.sum()))
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(target) - positives) / positives, device=x.device))
        optimizer = torch.optim.Adam(model.parameters(), lr=ctx.req("gnn_lr"), weight_decay=ctx.req("gnn_wd"))
        for _ in range(ctx.req("gnn_epochs")):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            criterion(model(x, ei)[idx], target).backward()
            optimizer.step()
        model.eval()
        return model

    def fit(self, task: Task, h_dev, ctx: Ctx) -> Fitted:
        x, ei = union(task.dev)
        ei = self._edges(ei, ctx)
        model = self._train(x, ei, task.labels, ctx.fit, ctx, task.input_dim)
        with torch.no_grad():
            scores = torch.sigmoid(model(x, ei))[ctx.val]
        threshold, f1, mcc = select_threshold(to_numpy(scores), to_numpy(task.labels[ctx.val]).astype(np.int64), ctx.req("threshold_grid"))
        final = self._train(x, ei, task.labels, ctx.refit, ctx, task.input_dim)
        return Fitted(final, threshold, f1, mcc, {"epochs": ctx.req("gnn_epochs"), "lr": ctx.req("gnn_lr")})

    @torch.no_grad()
    def predict(self, fitted, snapshots, h, ctx) -> np.ndarray:
        x, ei = union(snapshots)
        return to_numpy(torch.sigmoid(fitted.model(x, self._edges(ei, ctx))))
