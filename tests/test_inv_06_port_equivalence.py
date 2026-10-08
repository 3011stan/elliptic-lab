"""Invariante 6: mesmos snapshots e mesmos orçamentos que o hgcl-elliptic.

Requer: ELAB_PREPARED (preparado por este repositório), ELAB_REFERENCE_PREPARED (diretório
`artifacts/s003/prepared/<digest>` do hgcl-elliptic) e ELAB_REFERENCE_SRC (seu `src/`).
"""
import os
import sys
from pathlib import Path

import pytest
import torch

from elab.splits import build_budget, dev_labels

REF = os.environ.get("ELAB_REFERENCE_PREPARED")
REF_SRC = os.environ.get("ELAB_REFERENCE_SRC")
pytestmark = pytest.mark.original_data


@pytest.mark.skipif(not REF, reason="defina ELAB_REFERENCE_PREPARED")
def test_snapshots_match_reference(prepared):
    for s in prepared.snapshots:
        ref = torch.load(Path(REF) / "snapshots" / f"{s.step:02d}" / "graph.pt", map_location="cpu", weights_only=False)
        assert tuple(ref["tx_ids"]) == s.tx_ids
        assert torch.equal(ref["edge_index"], s.edge_index)
        assert torch.allclose(ref["x"], s.x, atol=1e-5)
        if s.labels is None:
            assert ref["labels"] is None
        else:
            assert torch.equal(ref["labels"], s.labels)


@pytest.mark.skipif(not REF_SRC, reason="defina ELAB_REFERENCE_SRC")
def test_budgets_match_reference(prepared):
    sys.path.insert(0, REF_SRC)
    from hgcl.studies.s003.splits import build_label_budgets
    labels = dev_labels(prepared.dev)
    seeds, fractions = (11, 23, 37, 53, 71), (0.01, 0.05, 0.10, 1.0)
    reference = build_label_budgets(labels, seeds=seeds, fractions=fractions)
    for seed in seeds:
        for fraction in fractions:
            assert build_budget(labels, seed=seed, fraction=fraction).digest == reference[(seed, fraction)].digest
