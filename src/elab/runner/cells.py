"""Células do experimento: expansão do matrix.yaml e agrupamento por pré-treino.

Uma célula é imutável e identificada por `família:método|variante:atributos:fração:seed`.
O grupo de pré-treino reúne as células que podem compartilhar o mesmo encoder (mesma
especificação de pré-treino e seed; a fração não entra). Um shard só contém grupos inteiros.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import yaml

from elab.methods.registry import get


@dataclass(frozen=True)
class Cell:
    family: str
    method: str
    variant: str
    features: str
    fraction: float
    seed: int
    overrides: tuple = field(default=())

    @property
    def key(self) -> str:
        return f"{self.family}:{self.method}|{self.variant}:{self.features}:{self.fraction:g}:{self.seed}"

    @property
    def slug(self) -> str:
        return self.key.replace(":", "__").replace("|", "--")

    @property
    def adaptation(self) -> bool:
        return dict(self.overrides).get("adaptation") == "causal"

    def cfg(self, base: dict) -> dict:
        return {**base, **dict(self.overrides), "feature_set": self.features}


def expand(matrix_path: str | Path) -> list[Cell]:
    spec = yaml.safe_load(Path(matrix_path).read_text())
    seeds = spec["seeds"]
    cells = []
    for family, body in spec["families"].items():
        entries = ([{"method": m, "variant": "base"} for m in body["methods"]] if "methods" in body else body["cells"])
        for entry in entries:
            overrides = tuple(sorted((entry.get("overrides") or {}).items()))
            for fraction in body["fractions"]:
                for seed in seeds:
                    cells.append(Cell(family, entry["method"], entry.get("variant", "base"), body["features"], float(fraction), int(seed), overrides))
    keys = [c.key for c in cells]
    if len(set(keys)) != len(keys):
        raise ValueError("células duplicadas no matrix.yaml")
    if len(cells) != spec["expected_cells"]:
        raise ValueError(f"matrix.yaml expandiu {len(cells)} células; esperado {spec['expected_cells']}")
    return cells


def pretrain_spec(cell: Cell, base_cfg: dict) -> dict | None:
    return get(cell.method).pretrain_spec(cell.cfg(base_cfg))


def group_key(cell: Cell, base_cfg: dict) -> str:
    spec = pretrain_spec(cell, base_cfg)
    if spec is None:
        return f"nossl:{cell.features}:{cell.seed}"
    # A adaptação parte do MESMO encoder do benchmark estático: fica no mesmo grupo (mesma máquina
    # e mesmo cache), para que adaptado − estático não misture não-determinismo entre máquinas.
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]
    return f"ssl:{cell.method}:{cell.features}:{cell.seed}:{digest}"
