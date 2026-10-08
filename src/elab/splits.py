"""Orçamentos de rótulos aninhados e estratificados (port exato do hgcl-elliptic).

Para cada seed e classe: embaralha os ids rotulados de 1–34 com `random.Random(seed*1009+classe)`,
separa 80% para ajuste e 20% para validação, e cada fração pega `ceil(fração·|pool|)` do
início de cada pool. O orçamento declarado inclui a validação; o refit usa ajuste ∪ validação.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import random
from typing import Mapping


@dataclass(frozen=True)
class Budget:
    seed: int
    fraction: float
    fit_ids: frozenset[str]
    validation_ids: frozenset[str]
    refit_ids: frozenset[str]
    digest: str


def build_budget(labels: Mapping[str, int], *, seed: int, fraction: float) -> Budget:
    by_class = {c: sorted(k for k, v in labels.items() if v == c) for c in (0, 1)}
    if any(len(ids) < 2 for ids in by_class.values()):
        raise ValueError("cada classe precisa de exemplos de ajuste e validação")
    fit_ids: set[str] = set()
    validation_ids: set[str] = set()
    for c, ids in by_class.items():
        shuffled = list(ids)
        random.Random(seed * 1009 + c).shuffle(shuffled)
        fit_count = min(max(1, math.floor(len(shuffled) * 0.8)), len(shuffled) - 1)
        fit_pool, validation_pool = shuffled[:fit_count], shuffled[fit_count:]
        fit_ids.update(fit_pool[: max(1, math.ceil(len(fit_pool) * fraction))])
        validation_ids.update(validation_pool[: max(1, math.ceil(len(validation_pool) * fraction))])
    canonical = {"seed": seed, "fraction": fraction, "fit": sorted(fit_ids), "validation": sorted(validation_ids)}
    digest = hashlib.sha256(json.dumps(canonical, sort_keys=True).encode()).hexdigest()
    return Budget(seed, fraction, frozenset(fit_ids), frozenset(validation_ids), frozenset(fit_ids | validation_ids), digest)


def dev_labels(snapshots) -> dict[str, int]:
    """Rótulos conhecidos (0/1) dos snapshots de desenvolvimento."""
    return {tx: int(l) for s in snapshots for tx, l in zip(s.tx_ids, s.labels.tolist()) if l in (0, 1)}
