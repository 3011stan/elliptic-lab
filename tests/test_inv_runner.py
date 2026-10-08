"""Invariantes 1, 3, 4, 8 e 9 com dados sintéticos pelo mesmo caminho da matriz."""
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from elab.data.prepare import save
from elab.data.sealed import SealError, unseal
from elab.methods import ssl
from elab.methods.base import Ctx
from elab.runner.cells import expand
from elab.runner.execute import PretrainCache, run_cell
from tests.synthetic import make, tiny_cfg

EXP = Path(__file__).resolve().parents[1] / "experiments" / "s003"
CFG = tiny_cfg(yaml.safe_load((EXP / "config.yaml").read_text()))
CELLS = {c.key: c for c in expand(EXP / "matrix.yaml")}
MACHINE = {"label": "test", "spec": {}}
REV = {"commit": None, "dirty": True}


def _run(key, tmp_path, prepared):
    return run_cell(CELLS[key], prepared, CFG, device=torch.device("cpu"), run_dir=tmp_path,
                    cache=PretrainCache(tmp_path / "cache"), machine=MACHINE, revision=REV)


def test_inv_01_test_labels_sealed_and_single_unseal(tmp_path):
    prepared, sealed = make()
    assert all(s.labels is None for s in prepared.test)
    out = save(prepared, sealed, tmp_path / "prep")
    run_dir = tmp_path / "run"
    assert unseal(out, run_dir, reason="t") == sealed
    with pytest.raises(SealError):
        unseal(out, run_dir, reason="t")


def test_inv_03_missing_hyperparameter_fails():
    with pytest.raises(KeyError):
        Ctx(seed=1, device=torch.device("cpu"), cfg={}).req("ssl_epochs")


def test_inv_03_effective_epochs_recorded(tmp_path):
    prepared, _ = make()
    record = _run("main:s003_txgcl|base:x182:0.01:11", tmp_path, prepared)
    assert record["pretrain"]["epochs"] == CFG["methods"]["ssl_epochs"]


def test_inv_04_supervised_gnn_uses_edges(tmp_path):
    from elab.methods.supervised_gnn import SupervisedGNN
    from elab.runner.execute import budget_ctx, build_task
    prepared, _ = make()
    task = build_task(prepared, "x182", torch.device("cpu"))
    ctx, _ = budget_ctx(task, prepared, CELLS["main:gcn|base:x182:0.01:11"], CELLS["main:gcn|base:x182:0.01:11"].cfg(CFG["methods"]), torch.device("cpu"))
    method = SupervisedGNN("gcn")
    fitted = method.fit(task, None, ctx)
    with_edges = method.predict(fitted, task.test, None, ctx)
    no_edges = [type(s)(s.step, s.tx_ids, s.x, torch.empty((2, 0), dtype=torch.long), None) for s in task.test]
    assert not np.allclose(with_edges, method.predict(fitted, no_edges, None, ctx))


def test_inv_08_adaptation_is_causal(tmp_path, monkeypatch):
    prepared, _ = make()
    seen = []
    original = ssl._Contrastive.pretrain
    def spy(self, task, ctx, *, snapshots, state=None, epochs):
        seen.append(max(s.step for s in snapshots))
        return original(self, task, ctx, snapshots=snapshots, state=state, epochs=epochs)
    monkeypatch.setattr(ssl._Contrastive, "pretrain", spy)
    _run("adaptation:s003_txgcl|causal_adapt:x182:0.01:11", tmp_path, prepared)
    assert seen[0] == 34                     # pré-treino base: só 1..34
    assert seen[1:] == list(range(35, 50))   # passo t só vê snapshots ≤ t


def test_inv_09_artifacts_complete(tmp_path):
    prepared, _ = make()
    n_test = sum(s.num_nodes for s in prepared.test)
    record = _run("main:s003_txgcl|base:x182:0.01:11", tmp_path, prepared)
    arrays = np.load(tmp_path / "cells" / CELLS["main:s003_txgcl|base:x182:0.01:11"].slug / "scores.npz")
    assert set(arrays.files) == {"scores", "dust_1", "dust_2", "dust_3", "noise_0.1", "noise_0.5", "noise_1"}
    assert all(arrays[k].shape == (n_test,) for k in arrays.files)
    assert record["threshold"] in CFG["methods"]["threshold_grid"]
    assert record["validation"]["f1_illicit"] >= 0 and record["diagnostics"]["effective_rank"] > 0


@pytest.mark.parametrize("key", [
    "main:mlp_x|base:x182:1:11", "main:random_forest|base:x182:0.01:11", "main:xgboost|base:x182:0.01:11",
    "main:graphsage|base:x182:0.01:11", "main:inspection_l_dgi|base:x182:0.01:11", "main:gcpal|base:x182:0.01:11",
    "features:s003_txgcl|base:x110:0.01:11", "representation:s003_txgcl|h_only:x182:0.01:11",
    "ablation:s003_txgcl|random_groups:x182:0.01:11", "ablation:s003_txgcl|no_knn:x182:0.01:11",
    "reverse_edges:s003_txgcl|reverse_edges:x182:0.01:11",
])
def test_every_cell_type_runs(tmp_path, key):
    prepared, _ = make()
    assert _run(key, tmp_path, prepared)["cell"] == key
