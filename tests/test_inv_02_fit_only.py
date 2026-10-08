"""Invariante 2: z-score ajustado só nos passos 1–34; mudar o teste não muda a normalização."""
import polars as pl
import torch

from elab.data.prepare import prepare
from tests.synthetic import NAMES


def _write(root, test_value: float):
    rows, classes, edges = [], [], []
    for step in range(1, 50):
        for i in range(3):
            tx = step * 10 + i
            value = test_value if step >= 35 else float(i + step)
            rows.append({"txId": tx, "Time step": step, **{n: value for n in NAMES}})
            classes.append({"txId": tx, "class": "1" if i == 0 else "2"})
        edges.append({"txId1": step * 10, "txId2": step * 10 + 1})
    pl.DataFrame(rows).write_csv(root / "txs_features.csv")
    pl.DataFrame(classes).write_csv(root / "txs_classes.csv")
    pl.DataFrame(edges).write_csv(root / "txs_edgelist.csv")


def test_normalizer_ignores_test_steps(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(); b.mkdir()
    _write(a, 0.0)
    _write(b, 1e6)
    pa, sealed = prepare(a)
    pb, _ = prepare(b)
    assert torch.equal(pa.center, pb.center) and torch.equal(pa.scale, pb.scale)
    assert all(s.labels is None for s in pa.test) and set(sealed) == set(range(35, 50))
