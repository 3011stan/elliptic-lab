"""Peças compartilhadas do pré-treino contrastivo, todas vetorizadas e no device.

- `DirectedGIN`: encoder GIN 2×128, `flow=source_to_target`. Estilo `layernorm` (port do
  hgcl-elliptic; TxGCL e GCPAL) ou `inspection_l` (Lo et al. 2022: MLP interno
  Linear→BatchNorm→ReLU→Linear→ReLU, sem norma externa).
- `knn_edges`: K vizinhos mais próximos dentro do snapshot (exclui o próprio nó), por cosseno
  (TxGCL) ou produto escalar `top-k(XXᵀ)` (GCPAL, Eq. 4).
- `positive_pairs`: pares positivos = próprio nó + vizinhos do grafo (+ KNN), formato (2, P).
- `multi_positive_loss`: InfoNCE multi-positivo simétrica (soma dos positivos dentro do log);
  `batched_multi_positive_loss` restringe os negativos a mini-batches de nós (GCPAL, B = 128).
- Visões: estocástica (máscara de atributos + remoção de arestas) e de bloco
  (`functional_blocks`, `random_individual`, `random_groups`).

Referência numérica: `tests/test_inv_07_loss_knn.py` compara com o loop Python original.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv


class DirectedGIN(nn.Module):
    def __init__(self, input_dim: int, hidden: int = 128, layers: int = 2, style: str = "layernorm") -> None:
        super().__init__()
        if style not in ("layernorm", "inspection_l"):
            raise ValueError(f"estilo de GIN desconhecido: {style}")
        self.style = style
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for i in range(layers):
            width = input_dim if i == 0 else hidden
            if style == "inspection_l":
                mlp = nn.Sequential(nn.Linear(width, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
            else:
                mlp = nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
                self.norms.append(nn.LayerNorm(hidden))
            self.convs.append(GINConv(mlp, train_eps=True, flow="source_to_target"))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if self.style == "inspection_l":
            for conv in self.convs:
                x = conv(x, edge_index)
            return x
        for conv, norm in zip(self.convs, self.norms):
            x = F.relu(norm(conv(x, edge_index)))
        return x


def projector(hidden: int = 128) -> nn.Module:
    return nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))


def with_reverse(edge_index: torch.Tensor) -> torch.Tensor:
    return torch.cat([edge_index, edge_index.flip(0)], dim=1)


@torch.no_grad()
def knn_edges(x: torch.Tensor, k: int, metric: str = "cosine") -> torch.Tensor:
    """Arestas âncora→vizinho para os k mais similares (formato (2, N·k)).

    `metric`: "cosine" (TxGCL, D04) ou "dot" (GCPAL, A_KNN = top-k(XXᵀ)).
    """
    n = x.shape[0]
    if k <= 0 or n < 2:
        return torch.empty((2, 0), dtype=torch.long, device=x.device)
    k = min(k, n - 1)
    if metric == "cosine":
        xn = F.normalize(x, dim=1)
        sim = xn @ xn.T
    elif metric == "dot":
        sim = x @ x.T
    else:
        raise ValueError(f"métrica de KNN desconhecida: {metric}")
    sim.fill_diagonal_(float("-inf"))
    neighbors = sim.topk(k, dim=1).indices
    anchors = torch.arange(n, device=x.device).repeat_interleave(k)
    return torch.stack([anchors, neighbors.reshape(-1)])


def positive_pairs(n: int, edge_index: torch.Tensor, knn: torch.Tensor, *, neighbors: str) -> torch.Tensor:
    """Pares (âncora, positivo). `neighbors`: 'both' (D04), 'successors' (versão antiga) ou 'none'."""
    device = edge_index.device
    parts = [torch.arange(n, device=device).repeat(2, 1)]
    if neighbors in ("both", "successors"):
        parts.append(edge_index)
    if neighbors == "both":
        parts.append(edge_index.flip(0))
    if knn.numel():
        parts.append(knn)
    pairs = torch.cat(parts, dim=1)
    return torch.unique(pairs, dim=1)


def positive_mask(n: int, pairs: torch.Tensor) -> torch.Tensor:
    mask = torch.zeros((n, n), dtype=torch.bool, device=pairs.device)
    mask[pairs[0], pairs[1]] = True
    return mask


def _directional(anchor: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, tau: float) -> torch.Tensor:
    sim = F.normalize(anchor, dim=1) @ F.normalize(target, dim=1).T / tau
    valid = (~mask).any(dim=1)  # âncora precisa de ao menos um negativo
    if not valid.any():
        raise ValueError("nenhuma âncora válida no snapshot")
    lse_all = torch.logsumexp(sim, dim=1)
    lse_pos = torch.logsumexp(sim.masked_fill(~mask, float("-inf")), dim=1)
    return (lse_all - lse_pos)[valid].mean()


def multi_positive_loss(left: torch.Tensor, right: torch.Tensor, mask: torch.Tensor, *, tau: float) -> torch.Tensor:
    return 0.5 * (_directional(left, right, mask, tau) + _directional(right, left, mask, tau))


def batched_multi_positive_loss(left: torch.Tensor, right: torch.Tensor, mask: torch.Tensor, *, tau: float,
                                batch: int, seed: int) -> torch.Tensor:
    """InfoNCE com negativos só dentro de mini-batches aleatórios de `batch` nós (GCPAL, Eq. 7).

    O encoder roda no snapshot inteiro; a perda é a média ponderada dos mini-batches, num único
    passo do otimizador por snapshot. Cada âncora mantém ao menos o próprio nó como positivo.
    """
    n = left.shape[0]
    order = torch.randperm(n, generator=_generator(seed)).to(left.device)
    total, count = left.new_zeros(()), 0
    for start in range(0, n, batch):
        idx = order[start:start + batch]
        if idx.numel() < 2:
            continue
        sub = mask[idx][:, idx]
        if not (~sub).any():
            continue
        total = total + multi_positive_loss(left[idx], right[idx], sub, tau=tau) * idx.numel()
        count += idx.numel()
    if count == 0:
        raise ValueError("nenhum mini-batch válido no snapshot")
    return total / count


def _generator(seed: int) -> torch.Generator:
    return torch.Generator(device="cpu").manual_seed(int(seed))


def stochastic_view(x: torch.Tensor, edge_index: torch.Tensor, *, seed: int, feature_drop: float, edge_drop: float):
    g = _generator(seed)
    feature_mask = (torch.rand(x.shape, generator=g) < feature_drop).to(x.device)
    keep = (torch.rand(edge_index.shape[1], generator=g) >= edge_drop).to(edge_index.device)
    return x.masked_fill(feature_mask, 0.0), edge_index[:, keep]


def block_columns(blocks: list[tuple[int, int]], *, policy: str, seed: int, partition_seed: int) -> torch.Tensor:
    """Colunas zeradas na visão de bloco.

    - functional_blocks: um bloco funcional inteiro, sorteado a cada aplicação.
    - random_individual: o mesmo número de colunas do bloco sorteado, escolhidas ao acaso.
    - random_groups: partição aleatória das colunas em grupos dos mesmos tamanhos dos blocos,
      FIXA por `partition_seed` (a seed da célula); sorteia-se só qual grupo zerar (D03/A7).
    """
    g = _generator(seed)
    chosen = int(torch.randint(0, len(blocks), (1,), generator=g))
    width = sum(end - start for start, end in blocks)
    if policy == "functional_blocks":
        start, end = blocks[chosen]
        return torch.arange(start, end)
    if policy == "random_individual":
        size = blocks[chosen][1] - blocks[chosen][0]
        return torch.randperm(width, generator=g)[:size].sort().values
    if policy == "random_groups":
        permutation = torch.randperm(width, generator=_generator(partition_seed))
        offsets, start = [], 0
        for b_start, b_end in blocks:
            offsets.append((start, start + b_end - b_start))
            start += b_end - b_start
        a, b = offsets[chosen]
        return permutation[a:b].sort().values
    raise ValueError(f"política de mascaramento desconhecida: {policy}")


def block_view(x: torch.Tensor, columns: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    out[:, columns.to(x.device)] = 0.0
    return out


# Diagnósticos geométricos (Wang & Isola 2020; effective rank de Roy & Vetterli).
@torch.no_grad()
def diagnostics(h: torch.Tensor, pairs: torch.Tensor, *, sample: int = 4096, seed: int = 0) -> dict[str, float]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    z = F.normalize(h.float(), dim=1)
    non_self = pairs[:, pairs[0] != pairs[1]]
    if non_self.shape[1]:
        pick = torch.randperm(non_self.shape[1], generator=g)[: sample * 4].to(z.device)
        a, b = non_self[:, pick]
        alignment = float((z[a] - z[b]).norm(dim=1).pow(2).mean())
    else:
        alignment = float("nan")
    idx = torch.randperm(z.shape[0], generator=g)[:sample].to(z.device)
    zs = z[idx]
    sq = (2 - 2 * (zs @ zs.T)).clamp_min(0)
    off = ~torch.eye(zs.shape[0], dtype=torch.bool, device=z.device)
    uniformity = float(torch.log(torch.exp(-2 * sq[off]).mean().clamp_min(1e-12)))
    sv = torch.linalg.svdvals(h.double()[idx])
    p = sv / sv.sum()
    p = p[p > 1e-12]
    effective_rank = float(torch.exp(-(p * p.log()).sum()))
    return {"alignment": alignment, "uniformity": uniformity, "effective_rank": effective_rank}
