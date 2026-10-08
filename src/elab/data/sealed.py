"""Rótulos de teste (passos 35–49) selados, com um único unseal por execução.

O unseal grava `UNSEALED.json` no diretório da execução (versionado no git). Se esse
arquivo já existir, um novo unseal é recusado: a avaliação no teste acontece uma vez só.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import torch


class SealError(RuntimeError):
    pass


def labels_digest(labels: dict[int, dict[str, int]]) -> str:
    canonical = json.dumps({str(k): v for k, v in sorted(labels.items())}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def unseal(prepared_dir: str | Path, run_dir: str | Path, *, reason: str) -> dict[int, dict[str, int]]:
    record = Path(run_dir) / "UNSEALED.json"
    if record.exists():
        raise SealError(f"rótulos de teste já liberados para esta execução: {record}")
    payload = torch.load(Path(prepared_dir) / "sealed-test-labels.pt", map_location="cpu", weights_only=False)
    labels = {int(k): dict(v) for k, v in payload["labels"].items()}
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({
        "unsealed_at": datetime.now(timezone.utc).isoformat(),
        "reason": reason,
        "labels_digest": labels_digest(labels),
    }, indent=2))
    return labels
