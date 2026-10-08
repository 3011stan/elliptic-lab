"""D12: fidelidade do GCPAL e do Inspection-L ao artigo, early stopping do MLP e continuação."""
import torch
import yaml
from pathlib import Path

from elab.methods.base import Ctx, Task
from elab.methods.contrastive import (DirectedGIN, batched_multi_positive_loss, knn_edges, multi_positive_loss,
                                      positive_mask, positive_pairs)
from elab.methods.downstream import fit_mlp
from elab.methods.ssl import GCPAL, TxGCL
from elab.data.prepare import Snapshot

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "experiments" / "s003" / "config.yaml").read_text())["methods"]


def test_gcpal_values_from_the_paper():
    assert (CFG["gcpal_lambda"], CFG["gcpal_knn_k"], CFG["gcpal_batch"]) == (0.1, 15, 128)
    assert (CFG["feature_drop"], CFG["edge_drop"]) == (0.1, 0.1)
    assert CFG["threshold_grid"] == [0.5]


def test_dot_knn_is_top_k_of_xxt():
    g = torch.Generator().manual_seed(1)
    x = torch.randn(30, 5, generator=g)
    edges = knn_edges(x, 4, "dot")
    sim = x @ x.T
    sim.fill_diagonal_(float("-inf"))
    for a in range(30):
        assert set(edges[1, edges[0] == a].tolist()) == set(sim[a].topk(4).indices.tolist())


def test_batched_loss_equals_full_loss_when_batch_covers_snapshot():
    g = torch.Generator().manual_seed(2)
    left, right = torch.randn(20, 8, generator=g), torch.randn(20, 8, generator=g)
    ei = torch.tensor([[0, 1, 2], [1, 2, 3]])
    mask = positive_mask(20, positive_pairs(20, ei, knn_edges(left, 2), neighbors="both"))
    full = multi_positive_loss(left, right, mask, tau=0.2)
    assert torch.allclose(batched_multi_positive_loss(left, right, mask, tau=0.2, batch=64, seed=0), full)
    assert not torch.allclose(batched_multi_positive_loss(left, right, mask, tau=0.2, batch=5, seed=0), full)


def _snapshot(n=40, seed=3):
    g = torch.Generator().manual_seed(seed)
    ei = torch.randint(0, n, (2, 60), generator=g)
    ei = torch.unique(ei[:, ei[0] != ei[1]], dim=1)
    return Snapshot(1, tuple(str(i) for i in range(n)), torch.randn(n, 6, generator=g), ei, torch.zeros(n, dtype=torch.long))


def test_gcpal_knn_view_aggregates_from_each_nodes_own_neighbors():
    s = _snapshot()
    seen = []

    class Spy(torch.nn.Module):
        def forward(self, x, edge_index):
            seen.append(edge_index)
            return x.repeat(1, 2)
    ctx = Ctx(11, torch.device("cpu"), {**CFG, "feature_set": "x182"})
    knn = knn_edges(s.x, 15, "dot")
    mask = positive_mask(s.num_nodes, positive_pairs(s.num_nodes, s.edge_index, knn, neighbors="both"))
    GCPAL()._loss(Spy(), torch.nn.Identity(), s, s.edge_index, knn, mask, 0, None, ctx)
    view = seen[2]
    # source_to_target: o destino agrega da origem; cada nó i deve receber dos SEUS 15 vizinhos.
    for i in range(s.num_nodes):
        assert set(view[0, view[1] == i].tolist()) == set(knn[1, knn[0] == i].tolist())


def test_inspection_l_gin_has_batchnorm_inside_mlp():
    enc = DirectedGIN(6, style="inspection_l")
    layers = [type(m).__name__ for m in enc.convs[0].nn]
    assert layers == ["Linear", "BatchNorm1d", "ReLU", "Linear", "ReLU"] and len(enc.convs) == 2


def test_continuation_advances_epoch_counter():
    s = _snapshot()
    task = Task([s], [], s.labels, list(s.tx_ids), [(0, 3), (3, 6)], 6)
    ctx = Ctx(11, torch.device("cpu"), {**CFG, "feature_set": "x182"})
    state = TxGCL().pretrain(task, ctx, snapshots=[s], epochs=2)
    assert state["epochs_done"] == 2
    assert TxGCL().pretrain(task, ctx, snapshots=[s], state=state, epochs=3)["epochs_done"] == 5


def test_mlp_trains_fixed_epochs_without_early_stopping():
    """D13: 500 épocas fixas (Elliptic++), no ajuste e no refit; validação só escolhe hiperparâmetros."""
    assert CFG["downstream_epochs"] == 500 and "downstream_patience" not in CFG
    g = torch.Generator().manual_seed(4)
    x = torch.randn(400, 5, generator=g)
    y = (x[:, 0] > 0.8).long()
    idx = torch.randperm(400, generator=g)
    ctx = Ctx(11, torch.device("cpu"), {**CFG, "mlp_hidden": [16, 32], "mlp_lr": [0.01], "mlp_wd": [0.0], "downstream_epochs": 60},
              fit=idx[:300], val=idx[300:], refit=idx)
    steps = []
    original = torch.optim.Adam.step
    def counting(self, *a, **k):
        steps.append(1)
        return original(self, *a, **k)
    torch.optim.Adam.step = counting
    try:
        fitted = fit_mlp(x, y, ctx)
    finally:
        torch.optim.Adam.step = original
    assert len(steps) == 60 * 3          # 2 candidatos + refit, cada um com exatamente 60 passos
    assert fitted.hparams["epochs"] == 60 and fitted.threshold == 0.5
