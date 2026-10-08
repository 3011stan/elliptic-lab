"""Classificador downstream MLP e seleção de threshold.

Épocas fixas (`downstream_epochs`), sem early stopping, como no Elliptic++ (Elmougy & Liu,
§4.2: 500 épocas). A validação só escolhe hidden × lr × wd, pelo (F1 ilícito, MCC) de validação
no threshold da grade e, no empate, pela menor perda de validação. Refit em ajuste ∪ validação
pelas mesmas épocas, mantendo o threshold (D13).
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


def _train(inputs, labels, idx, *, hidden, lr, wd, epochs, seed, pos_weight):
    torch.manual_seed(seed)
    model = MLP(inputs.shape[1], hidden).to(inputs.device)
    target = labels[idx].float()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=inputs.device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    model.train()
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        criterion(model(inputs[idx]), target).backward()
        optimizer.step()
    model.eval()
    return model, criterion


def fit_mlp(inputs: torch.Tensor, labels: torch.Tensor, ctx: Ctx) -> Fitted:
    grid = ctx.req("threshold_grid")
    pos_weight = _pos_weight(labels[ctx.fit])
    epochs = ctx.req("downstream_epochs")
    val_labels = to_numpy(labels[ctx.val]).astype(np.int64)
    candidates = []
    for hidden in ctx.req("mlp_hidden"):
        for lr in ctx.req("mlp_lr"):
            for wd in ctx.req("mlp_wd"):
                model, criterion = _train(inputs, labels, ctx.fit, hidden=hidden, lr=lr, wd=wd, epochs=epochs,
                                          seed=ctx.seed, pos_weight=pos_weight)
                with torch.no_grad():
                    logits = model(inputs[ctx.val])
                    val_loss = float(criterion(logits, labels[ctx.val].float()))
                threshold, f1, mcc = select_threshold(to_numpy(torch.sigmoid(logits)), val_labels, grid)
                candidates.append(((f1, mcc, -val_loss), threshold, hidden, lr, wd))
    key, threshold, hidden, lr, wd = max(candidates, key=lambda c: c[0])
    model, _ = _train(inputs, labels, ctx.refit, hidden=hidden, lr=lr, wd=wd, epochs=epochs, seed=ctx.seed, pos_weight=pos_weight)
    return Fitted(model, threshold, key[0], key[1], {"hidden": hidden, "lr": lr, "wd": wd, "pos_weight": pos_weight,
                                                     "epochs": epochs, "val_loss": -key[2]})


@torch.no_grad()
def mlp_scores(fitted: Fitted, inputs: torch.Tensor) -> np.ndarray:
    return to_numpy(torch.sigmoid(fitted.model(inputs)))
