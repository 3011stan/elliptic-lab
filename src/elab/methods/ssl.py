"""Métodos com pré-treino auto-supervisionado: inspection_l_dgi, gcpal, s003_txgcl.

- TxGCL (proposto): 2 visões (estocástica + bloco funcional), positivos D04, encoder congelado,
  MLP sobre H‖X (ou só H em `representation=h_only`).
- GCPAL (D05, D12): 3 visões (2 estocásticas + visão KNN), L = λ·L(G′,G″) + (1−λ)·L(G″,G_KNN),
  valores do artigo para o Elliptic (λ = 0,1; k = 15 por top-k(XXᵀ); negativos em mini-batches
  de 128). Na visão KNN cada nó agrega dos seus k vizinhos (A_KNN). MLP sobre H‖X.
- Inspection-L (D06, D12): DGI com corrupção por permutação de linhas, GIN no estilo do artigo
  (BatchNorm no MLP interno), encoder compartilhado e treinado em sequência, RF sobre H‖X.

Continuação (adaptação, D07): `state["epochs_done"]` faz as sementes das visões continuarem a
contagem de épocas, em vez de repetir as mesmas perturbações a cada passo t.

`pretrain` recebe a lista de snapshots a usar (1–34 no benchmark; 1..t na adaptação) e pode
partir de um `state` anterior. Nunca recebe rótulos.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from sklearn.ensemble import RandomForestClassifier

from elab.data.prepare import Snapshot
from elab.methods.base import Ctx, Fitted, Task, to_numpy, union
from elab.methods.contrastive import (
    DirectedGIN, batched_multi_positive_loss, block_columns, block_view, diagnostics, knn_edges, multi_positive_loss,
    positive_mask, positive_pairs, projector, stochastic_view, with_reverse,
)
from elab.methods.downstream import fit_mlp, mlp_scores, select_threshold


def _view_seed(ctx: Ctx, epoch: int, step: int, salt: int = 0) -> int:
    return ctx.seed * 1_000_003 + epoch * 1009 + step * 7 + salt


class _Contrastive:
    """Base de TxGCL e GCPAL."""
    name = ""
    spec_keys: tuple[str, ...] = ()
    knn_key = "knn_k"        # chave do config com o K do KNN (positivos e, no GCPAL, a visão)
    knn_metric = "cosine"

    def pretrain_spec(self, cfg):
        return {k: cfg[k] for k in self.spec_keys} | {"method": self.name}

    def _encoder_edges(self, s: Snapshot, ctx: Ctx) -> torch.Tensor:
        return with_reverse(s.edge_index) if ctx.cfg.get("reverse_edges") else s.edge_index

    def _modules(self, input_dim: int, ctx: Ctx, state):
        torch.manual_seed(ctx.seed)
        enc, proj = DirectedGIN(input_dim).to(ctx.device), projector().to(ctx.device)
        if state is not None:
            enc.load_state_dict(state["encoder"])
            proj.load_state_dict(state["projector"])
        return enc, proj

    def _snapshot_inputs(self, snapshots, ctx):
        prepared = []
        for s in snapshots:
            if s.num_nodes < 2:
                continue
            knn = knn_edges(s.x, ctx.req(self.knn_key), self.knn_metric)
            pairs = positive_pairs(s.num_nodes, s.edge_index, knn, neighbors=ctx.req("positive_neighbors"))
            prepared.append((s, self._encoder_edges(s, ctx), knn, pairs))
        return prepared

    def _loss(self, enc, proj, s, edges, knn, mask, epoch, task, ctx):  # pragma: no cover
        raise NotImplementedError

    def pretrain(self, task: Task, ctx: Ctx, *, snapshots, state=None, epochs: int) -> dict:
        enc, proj = self._modules(task.input_dim, ctx, state)
        optimizer = torch.optim.Adam([*enc.parameters(), *proj.parameters()], lr=ctx.req("ssl_lr"), weight_decay=ctx.req("ssl_wd"))
        if state is not None and "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        inputs = self._snapshot_inputs(snapshots, ctx)
        losses = []
        start = state.get("epochs_done", 0) if state is not None else 0
        for epoch in range(start, start + epochs):
            total = 0.0
            for s, edges, knn, pairs in inputs:
                optimizer.zero_grad(set_to_none=True)
                loss = self._loss(enc, proj, s, edges, knn, positive_mask(s.num_nodes, pairs), epoch, task, ctx)
                loss.backward()
                optimizer.step()
                total += float(loss.detach())
            losses.append(total / max(1, len(inputs)))
        return {"encoder": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
                "projector": {k: v.detach().cpu() for k, v in proj.state_dict().items()},
                "optimizer": optimizer.state_dict(), "losses": losses, "epochs_done": start + epochs}

    @torch.no_grad()
    def embed(self, state, snapshots, task: Task, ctx: Ctx) -> torch.Tensor:
        enc, _ = self._modules(task.input_dim, ctx, state)
        enc.eval()
        x, ei = union(snapshots)
        if ctx.cfg.get("reverse_edges"):
            ei = with_reverse(ei)
        return enc(x, ei)

    def diagnostics(self, h_dev: torch.Tensor, task: Task, ctx: Ctx) -> dict:
        _, ei = union(task.dev)
        pairs = positive_pairs(h_dev.shape[0], ei, torch.empty((2, 0), dtype=torch.long, device=ei.device), neighbors="both")
        return diagnostics(h_dev, pairs, seed=ctx.seed)

    def _inputs(self, h, snapshots, ctx):
        x = torch.cat([s.x for s in snapshots])
        return h if ctx.cfg.get("representation") == "h_only" else torch.cat([h, x], dim=1)

    def fit(self, task: Task, h_dev, ctx: Ctx) -> Fitted:
        return fit_mlp(self._inputs(h_dev, task.dev, ctx), task.labels, ctx)

    def predict(self, fitted, snapshots, h, ctx) -> np.ndarray:
        return mlp_scores(fitted, self._inputs(h, snapshots, ctx))


class TxGCL(_Contrastive):
    name = "s003_txgcl"
    spec_keys = ("ssl_epochs", "ssl_lr", "ssl_wd", "tau", "feature_drop", "edge_drop", "knn_k",
                 "positive_neighbors", "masking", "reverse_edges", "feature_set")

    def _loss(self, enc, proj, s, edges, knn, mask, epoch, task, ctx):
        x1, e1 = stochastic_view(s.x, edges, seed=_view_seed(ctx, epoch, s.step), feature_drop=ctx.req("feature_drop"), edge_drop=ctx.req("edge_drop"))
        columns = block_columns(task.blocks, policy=ctx.req("masking"), seed=_view_seed(ctx, epoch, s.step, 1), partition_seed=ctx.seed)
        z1 = proj(enc(x1, e1))
        z2 = proj(enc(block_view(s.x, columns), edges))
        return multi_positive_loss(z1, z2, mask, tau=ctx.req("tau"))


class GCPAL(_Contrastive):
    name = "gcpal"
    spec_keys = ("ssl_epochs", "ssl_lr", "ssl_wd", "tau", "feature_drop", "edge_drop", "gcpal_knn_k",
                 "gcpal_batch", "positive_neighbors", "gcpal_lambda", "reverse_edges", "feature_set")
    knn_key = "gcpal_knn_k"
    knn_metric = "dot"

    def _loss(self, enc, proj, s, edges, knn, mask, epoch, task, ctx):
        fd, ed = ctx.req("feature_drop"), ctx.req("edge_drop")
        x1, e1 = stochastic_view(s.x, edges, seed=_view_seed(ctx, epoch, s.step), feature_drop=fd, edge_drop=ed)
        x2, e2 = stochastic_view(s.x, edges, seed=_view_seed(ctx, epoch, s.step, 2), feature_drop=fd, edge_drop=ed)
        # knn é âncora→vizinho; invertido, cada nó agrega dos seus k vizinhos (A_KNN·X).
        z1, z2, z3 = proj(enc(x1, e1)), proj(enc(x2, e2)), proj(enc(s.x, knn.flip(0)))
        lam, tau, batch = ctx.req("gcpal_lambda"), ctx.req("tau"), ctx.req("gcpal_batch")
        seed = _view_seed(ctx, epoch, s.step, 3)
        return (lam * batched_multi_positive_loss(z1, z2, mask, tau=tau, batch=batch, seed=seed)
                + (1 - lam) * batched_multi_positive_loss(z2, z3, mask, tau=tau, batch=batch, seed=seed))


class InspectionL:
    name = "inspection_l_dgi"

    def pretrain_spec(self, cfg):
        return {k: cfg[k] for k in ("dgi_epochs", "dgi_lr", "feature_set")} | {"method": self.name, "gin": "inspection_l"}

    def _modules(self, input_dim, ctx, state):
        torch.manual_seed(ctx.seed)
        enc = DirectedGIN(input_dim, style="inspection_l").to(ctx.device)
        disc = nn.Bilinear(128, 128, 1).to(ctx.device)
        if state is not None:
            enc.load_state_dict(state["encoder"])
            disc.load_state_dict(state["discriminator"])
        return enc, disc

    def pretrain(self, task: Task, ctx: Ctx, *, snapshots, state=None, epochs: int) -> dict:
        enc, disc = self._modules(task.input_dim, ctx, state)
        optimizer = torch.optim.Adam([*enc.parameters(), *disc.parameters()], lr=ctx.req("dgi_lr"))
        bce = nn.functional.binary_cross_entropy_with_logits
        g = torch.Generator(device="cpu").manual_seed(ctx.seed)
        losses = []
        for s in snapshots:  # sequencial, encoder compartilhado (Lo et al. 2022)
            if s.num_nodes < 2:
                continue
            enc.train()
            for _ in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                pos = enc(s.x, s.edge_index)
                neg = enc(s.x[torch.randperm(s.num_nodes, generator=g).to(s.x.device)], s.edge_index)
                summary = torch.sigmoid(pos.mean(dim=0)).expand_as(pos)
                lp, ln = disc(pos, summary).squeeze(-1), disc(neg, summary).squeeze(-1)
                loss = bce(lp, torch.ones_like(lp)) + bce(ln, torch.zeros_like(ln))
                loss.backward()
                optimizer.step()
            losses.append(float(loss.detach()))
        return {"encoder": {k: v.detach().cpu() for k, v in enc.state_dict().items()},
                "discriminator": {k: v.detach().cpu() for k, v in disc.state_dict().items()}, "losses": losses}

    @torch.no_grad()
    def embed(self, state, snapshots, task: Task, ctx: Ctx) -> torch.Tensor:
        enc, _ = self._modules(task.input_dim, ctx, state)
        enc.eval()
        x, ei = union(snapshots)
        return enc(x, ei)

    def diagnostics(self, h_dev, task, ctx) -> dict:
        _, ei = union(task.dev)
        pairs = positive_pairs(h_dev.shape[0], ei, torch.empty((2, 0), dtype=torch.long, device=ei.device), neighbors="both")
        return diagnostics(h_dev, pairs, seed=ctx.seed)

    def fit(self, task: Task, h_dev, ctx: Ctx) -> Fitted:
        inputs = to_numpy(torch.cat([h_dev, torch.cat([s.x for s in task.dev])], dim=1))
        y = to_numpy(task.labels).astype(np.int64)
        fit, val, refit = (to_numpy(i).astype(np.int64) for i in (ctx.fit, ctx.val, ctx.refit))
        build = lambda: RandomForestClassifier(n_estimators=ctx.req("dgi_rf_estimators"), random_state=ctx.seed, n_jobs=ctx.req("cpu_jobs"))
        model = build().fit(inputs[fit], y[fit])
        threshold, f1, mcc = select_threshold(model.predict_proba(inputs[val])[:, 1], y[val], ctx.req("threshold_grid"))
        final = build().fit(inputs[refit], y[refit])
        return Fitted(final, threshold, f1, mcc, {"n_estimators": ctx.req("dgi_rf_estimators")})

    def predict(self, fitted, snapshots, h, ctx) -> np.ndarray:
        inputs = to_numpy(torch.cat([h, torch.cat([s.x for s in snapshots])], dim=1))
        return fitted.model.predict_proba(inputs)[:, 1]
