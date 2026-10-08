"""Contratos compartilhados pelos métodos.

Um método é um objeto com:
- `pretrain_spec(cfg) -> dict | None`: o que define o pré-treino (chave de cache); None = sem pré-treino.
- `pretrain(task, ctx, state=None, snapshots=None, epochs=None) -> dict` (state_dicts): só sem rótulos.
- `embed(state, snapshots, ctx) -> Tensor` concatenado na ordem dos snapshots.
- `fit(task, h_dev, ctx) -> Fitted`: supervisionado, só com os ids do orçamento.
- `predict(fitted, snapshots, h, ctx) -> np.ndarray` de scores na ordem dos snapshots.

Todo hiperparâmetro vem de `ctx.cfg` (config.yaml + overrides da célula). Nenhum valor padrão
em assinatura de função (invariante 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from elab.data.prepare import Snapshot


@dataclass
class Task:
    """Dados de uma célula já com o conjunto de atributos selecionado e no device."""
    dev: list[Snapshot]
    test: list[Snapshot]
    labels: torch.Tensor          # rótulos dos snapshots de dev concatenados (-1 = desconhecido)
    dev_ids: list[str]
    blocks: list[tuple[int, int]]  # blocos funcionais no espaço de colunas selecionado
    input_dim: int


@dataclass
class Ctx:
    seed: int
    device: torch.device
    cfg: dict
    fit: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    val: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))
    refit: torch.Tensor = field(default_factory=lambda: torch.empty(0, dtype=torch.long))

    def req(self, key: str) -> Any:
        if key not in self.cfg:
            raise KeyError(f"hiperparâmetro ausente no config: {key}")
        return self.cfg[key]


@dataclass
class Fitted:
    model: Any
    threshold: float
    val_f1: float
    val_mcc: float
    hparams: dict


def union(snapshots: list[Snapshot]) -> tuple[torch.Tensor, torch.Tensor]:
    """União disjunta dos snapshots (equivalente a processá-los separadamente numa GNN local)."""
    xs, edges, offset = [], [], 0
    for s in snapshots:
        xs.append(s.x)
        edges.append(s.edge_index + offset)
        offset += s.num_nodes
    return torch.cat(xs), torch.cat(edges, dim=1)


def to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()
