"""Classificador downstream MLP e seleção de threshold.

Busca: hidden × lr × wd. Cada candidato treina até `downstream_epochs` com early stopping pela
perda BCE de validação (contínua; o F1 de validação é quantizado quando há poucas ilícitas) e
paciência `downstream_patience`. Na melhor época, o threshold sai da grade do config pelo
(F1 ilícito, MCC) de validação. O candidato vencedor é o de maior (F1, MCC) e, no empate, menor
perda de validação. Refit em ajuste ∪ validação pelo MESMO número de épocas da melhor época
(D12), mantendo o threshold selecionado.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from sklearn.metrics import f1_score, matthews_corrcoef

from elab.methods.base import Ctx, Fitted, to_numpy


def select_threshold(scores: np.ndarray, labels: np.ndarray, grid) -> tuple[float, float, float]:
    best = None
    for threshold in grid:
        predicted = (scores >= threshold).astype(np.int64)
        item = (float(f1_score(labels, predicted, pos_label=1, zero_division=0)),
                float(matthews_corrcoef(labels, predicted)), float(threshold))
        if best is None or (item[0], item[1], -item[2]) > (best[0], best[1], -best[2]):
            best = item
    f1, mcc, threshold = best
    return threshold, f1, mcc


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _pos_weight(labels: torch.Tensor) -> float:
    positives = max(1, int(labels.sum()))
    return (len(labels) - positives) / positives


def _train(inputs, labels, idx, *, hidden, lr, wd, epochs, seed, pos_weight, val=None, patience=None):
    """Sem `val`: treina exatamente `epochs`. Com `val`: early stopping pela perda de validação;
    devolve (modelo na melhor época, melhor época, perda de validação nela)."""
    torch.manual_seed(seed)
    model = MLP(inputs.shape[1], hidden).to(inputs.device)
    target = labels[idx].float()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=inputs.device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, stale = None, 0
    val_target = labels[val].float() if val is not None else None
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        criterion(model(inputs[idx]), target).backward()
        optimizer.step()
        if val is None:
            continue
        model.eval()
        with torch.no_grad():
            loss = float(criterion(model(inputs[val]), val_target))
        if best is None or loss < best[0]:
            best, stale = (loss, epoch, deepcopy(model.state_dict())), 0
        else:
            stale += 1
            if stale >= patience:
                break
    if val is None:
        return model
    model.load_state_dict(best[2])
    model.eval()
    return model, best[1], best[0]


def fit_mlp(inputs: torch.Tensor, labels: torch.Tensor, ctx: Ctx) -> Fitted:
    grid = ctx.req("threshold_grid")
    pos_weight = _pos_weight(labels[ctx.fit])
    epochs, patience = ctx.req("downstream_epochs"), ctx.req("downstream_patience")
    val_labels = to_numpy(labels[ctx.val]).astype(np.int64)
    candidates = []
    for hidden in ctx.req("mlp_hidden"):
        for lr in ctx.req("mlp_lr"):
            for wd in ctx.req("mlp_wd"):
                model, best_epoch, val_loss = _train(inputs, labels, ctx.fit, hidden=hidden, lr=lr, wd=wd, epochs=epochs,
                                                     seed=ctx.seed, pos_weight=pos_weight, val=ctx.val, patience=patience)
                with torch.no_grad():
                    scores = to_numpy(torch.sigmoid(model(inputs[ctx.val])))
                threshold, f1, mcc = select_threshold(scores, val_labels, grid)
                candidates.append(((f1, mcc, -val_loss), threshold, hidden, lr, wd, best_epoch))
    key, threshold, hidden, lr, wd, best_epoch = max(candidates, key=lambda c: c[0])
    model = _train(inputs, labels, ctx.refit, hidden=hidden, lr=lr, wd=wd, epochs=best_epoch, seed=ctx.seed, pos_weight=pos_weight)
    model.eval()
    return Fitted(model, threshold, key[0], key[1], {"hidden": hidden, "lr": lr, "wd": wd, "pos_weight": pos_weight,
                                                     "best_epoch": best_epoch, "val_loss": -key[2]})


@torch.no_grad()
def mlp_scores(fitted: Fitted, inputs: torch.Tensor) -> np.ndarray:
    return to_numpy(torch.sigmoid(fitted.model(inputs)))
