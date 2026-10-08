"""Elliptic++ CSV -> 49 snapshots Tx->Tx normalizados, com rótulos de teste selados.

Contrato:
- Ordem dos nós em cada snapshot: `txId` como string, ordem lexicográfica.
- Rótulos: 1 = ilícita, 0 = lícita, -1 = desconhecida. Snapshots de teste têm `labels=None`.
- Atributos: 93 locais + 72 agregados + 17 aumentados (182), nulos -> 0.
- z-score ajustado só nos passos de desenvolvimento (1..34), desvio populacional.
- Arestas: dirigidas, sem duplicatas nem self-loops, ordenadas por (origem, destino).

Port fiel de `hgcl.studies.s003.data` (hgcl-elliptic), verificado por `test_inv_06`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Mapping

import numpy as np
import polars as pl
import torch

CORE_FILES = ("txs_features.csv", "txs_classes.csv", "txs_edgelist.csv")
CLASS_MAP = {"1": 1, "2": 0, "3": -1}
GROUP_SIZES = {"local": 93, "aggregate": 72, "augmented": 17}
FEATURE_SETS = {"x182": ("local", "aggregate", "augmented"), "x110": ("local", "augmented")}
DEV_STEPS = tuple(range(1, 35))
TEST_STEPS = tuple(range(35, 50))
PREP_VERSION = "elab-prep-1"


class DataError(ValueError):
    """Violação de um invariante da fonte ou da preparação."""


@dataclass(frozen=True)
class Snapshot:
    step: int
    tx_ids: tuple[str, ...]
    x: torch.Tensor
    edge_index: torch.Tensor
    labels: torch.Tensor | None

    @property
    def num_nodes(self) -> int:
        return len(self.tx_ids)

    def with_x(self, x: torch.Tensor) -> "Snapshot":
        return Snapshot(self.step, self.tx_ids, x, self.edge_index, self.labels)


@dataclass(frozen=True)
class Prepared:
    snapshots: tuple[Snapshot, ...]
    feature_names: tuple[str, ...]
    center: torch.Tensor
    scale: torch.Tensor
    data_digest: str
    source_sha256: Mapping[str, str] = field(default_factory=dict)

    def steps(self, steps) -> list[Snapshot]:
        wanted = set(steps)
        return [s for s in self.snapshots if s.step in wanted]

    @property
    def dev(self) -> list[Snapshot]:
        return self.steps(DEV_STEPS)

    @property
    def test(self) -> list[Snapshot]:
        return self.steps(TEST_STEPS)

    def raw(self, x: torch.Tensor) -> torch.Tensor:
        """Desfaz o z-score (necessário para perturbações no espaço do problema)."""
        return x * self.scale + self.center

    def normalize(self, raw: torch.Tensor) -> torch.Tensor:
        return (raw - self.center) / self.scale


def group_slices() -> dict[str, slice]:
    out, start = {}, 0
    for name, size in GROUP_SIZES.items():
        out[name] = slice(start, start + size)
        start += size
    return out


def feature_columns(feature_set: str) -> torch.Tensor:
    """Índices das colunas de X para um conjunto de atributos (x182 ou x110)."""
    if feature_set not in FEATURE_SETS:
        raise DataError(f"conjunto de atributos desconhecido: {feature_set}")
    slices = group_slices()
    return torch.cat([torch.arange(slices[g].start, slices[g].stop) for g in FEATURE_SETS[feature_set]])


def feature_blocks(feature_set: str) -> list[tuple[int, int]]:
    """Blocos funcionais (início, fim) no espaço de colunas já selecionado."""
    blocks, start = [], 0
    for group in FEATURE_SETS[feature_set]:
        blocks.append((start, start + GROUP_SIZES[group]))
        start += GROUP_SIZES[group]
    return blocks


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _split_columns(columns: list[str]) -> tuple[list[str], list[str], list[str]]:
    local = [c for c in columns if c.startswith("Local_feature_")]
    aggregate = [c for c in columns if c.startswith("Aggregate_feature_")]
    excluded = {"txId", "Time step", *local, *aggregate}
    augmented = [c for c in columns if c not in excluded]
    if (len(local), len(aggregate), len(augmented)) != (93, 72, 17):
        raise DataError("grupos de atributos esperados: 93, 72, 17")
    return local, aggregate, augmented


def prepare(data_root: str | Path) -> tuple[Prepared, dict[int, dict[str, int]]]:
    """Lê os CSVs originais e devolve (dados preparados, rótulos de teste para selar)."""
    root = Path(data_root)
    for name in CORE_FILES:
        if not (root / name).is_file():
            raise DataError(f"arquivo obrigatório ausente: {name}")
    shas = {name: _sha256(root / name) for name in CORE_FILES}

    features = pl.read_csv(root / "txs_features.csv").with_columns(pl.col("txId").cast(pl.String))
    local, aggregate, augmented = _split_columns(features.columns)
    names = local + aggregate + augmented
    features = features.with_columns(pl.col(names).fill_null(0.0))
    if features["txId"].n_unique() != features.height:
        raise DataError("txId duplicado em txs_features")
    classes = pl.read_csv(root / "txs_classes.csv").with_columns(pl.col("txId").cast(pl.String), pl.col("class").cast(pl.String))
    label_of = {tx: CLASS_MAP[c] for tx, c in classes.iter_rows()}
    edges = pl.read_csv(root / "txs_edgelist.csv").with_columns(pl.col("txId1").cast(pl.String), pl.col("txId2").cast(pl.String))
    step_of = dict(features.select("txId", "Time step").iter_rows())

    by_step: dict[int, list[tuple[str, str]]] = {}
    for a, b in edges.iter_rows():
        if a not in step_of or b not in step_of:
            raise DataError("aresta referencia transação inexistente")
        if step_of[a] != step_of[b]:
            raise DataError("aresta cruza time steps")
        by_step.setdefault(int(step_of[a]), []).append((a, b))

    raw_snapshots = []
    for step in range(1, 50):
        frame = features.filter(pl.col("Time step") == step).sort("txId")
        tx_ids = tuple(frame["txId"].to_list())
        index = {tx: i for i, tx in enumerate(tx_ids)}
        x = torch.tensor(frame.select(names).to_numpy(), dtype=torch.float32)
        labels = torch.tensor([label_of.get(tx, -1) for tx in tx_ids], dtype=torch.int64)
        unique = {(a, b) for a, b in by_step.get(step, []) if a != b}
        ordered = sorted(unique, key=lambda e: (index[e[0]], index[e[1]]))
        edge_index = (
            torch.tensor([[index[a] for a, _ in ordered], [index[b] for _, b in ordered]], dtype=torch.long)
            if ordered else torch.empty((2, 0), dtype=torch.long)
        )
        raw_snapshots.append(Snapshot(step, tx_ids, x, edge_index, labels))

    joined = torch.cat([s.x for s in raw_snapshots if s.step in DEV_STEPS])
    center = joined.mean(dim=0)
    scale = joined.std(dim=0, unbiased=False)
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)

    sealed: dict[int, dict[str, int]] = {}
    snapshots = []
    for s in raw_snapshots:
        x = (s.x - center) / scale
        if s.step in TEST_STEPS:
            sealed[s.step] = {tx: int(l) for tx, l in zip(s.tx_ids, s.labels.tolist()) if l in (0, 1)}
            snapshots.append(Snapshot(s.step, s.tx_ids, x, s.edge_index, None))
        else:
            snapshots.append(Snapshot(s.step, s.tx_ids, x, s.edge_index, s.labels))

    # Digest portável entre plataformas: hashes dos CSVs + versão da preparação (não depende de
    # somas em ponto flutuante, que podem variar no último bit entre ARM e x86).
    digest = hashlib.sha256(json.dumps({"sources": shas, "prep": PREP_VERSION}, sort_keys=True).encode())
    prepared = Prepared(tuple(snapshots), tuple(names), center, scale, digest.hexdigest(), shas)
    return prepared, sealed


def save(prepared: Prepared, sealed: Mapping[int, Mapping[str, int]], out_dir: str | Path) -> Path:
    out = Path(out_dir) / prepared.data_digest[:16]
    out.mkdir(parents=True, exist_ok=True)
    torch.save({
        "snapshots": [(s.step, s.tx_ids, s.x, s.edge_index, s.labels) for s in prepared.snapshots],
        "feature_names": prepared.feature_names, "center": prepared.center, "scale": prepared.scale,
        "data_digest": prepared.data_digest, "source_sha256": dict(prepared.source_sha256),
    }, out / "prepared.pt")
    torch.save({"labels": {int(k): dict(v) for k, v in sealed.items()}}, out / "sealed-test-labels.pt")
    (out / "manifest.json").write_text(json.dumps({
        "data_digest": prepared.data_digest, "source_sha256": dict(prepared.source_sha256),
        "nodes": sum(s.num_nodes for s in prepared.snapshots),
        "edges": int(sum(s.edge_index.shape[1] for s in prepared.snapshots)),
    }, indent=2))
    return out


def load(prepared_dir: str | Path) -> Prepared:
    payload = torch.load(Path(prepared_dir) / "prepared.pt", map_location="cpu", weights_only=False)
    snapshots = tuple(Snapshot(*row) for row in payload["snapshots"])
    return Prepared(snapshots, tuple(payload["feature_names"]), payload["center"], payload["scale"],
                    payload["data_digest"], payload["source_sha256"])


def test_order(prepared: Prepared) -> list[tuple[int, str]]:
    """Ordem canônica dos nós de teste usada em todos os arrays de score."""
    return [(s.step, tx) for s in prepared.test for tx in s.tx_ids]


def test_order_digest(prepared: Prepared) -> str:
    return hashlib.sha256("\n".join(f"{st}:{tx}" for st, tx in test_order(prepared)).encode()).hexdigest()


def as_numpy_labels(snapshots: list[Snapshot]) -> np.ndarray:
    return torch.cat([s.labels for s in snapshots]).numpy()
