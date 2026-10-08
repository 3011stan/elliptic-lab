"""Dados sintéticos pequenos com a mesma estrutura do Elliptic++ (49 snapshots, 182 atributos)."""
import torch

from elab.data.prepare import Prepared, Snapshot, save

NAMES = tuple([f"Local_feature_{i}" for i in range(1, 94)] + [f"Aggregate_feature_{i}" for i in range(1, 73)] +
              ["in_txs_degree", "out_txs_degree", "total_BTC", "fees", "size", "num_input_addresses", "num_output_addresses",
               "in_BTC_min", "in_BTC_max", "in_BTC_mean", "in_BTC_median", "in_BTC_total",
               "out_BTC_min", "out_BTC_max", "out_BTC_mean", "out_BTC_median", "out_BTC_total"])


def make(n: int = 40, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    snaps, sealed = [], {}
    for step in range(1, 50):
        ids = tuple(f"{step:02d}-{i:03d}" for i in range(n))
        labels = torch.randint(-1, 2, (n,), generator=g)
        labels[:3], labels[3:6] = 1, 0
        x = torch.randn(n, 182, generator=g) + labels.clamp_min(0).float().unsqueeze(1)
        src = torch.randint(0, n, (n,), generator=g)
        dst = torch.randint(0, n, (n,), generator=g)
        keep = src != dst
        ei = torch.unique(torch.stack([src[keep], dst[keep]]), dim=1)
        if step >= 35:
            sealed[step] = {tx: int(l) for tx, l in zip(ids, labels.tolist()) if l in (0, 1)}
            snaps.append(Snapshot(step, ids, x, ei, None))
        else:
            snaps.append(Snapshot(step, ids, x, ei, labels))
    return Prepared(tuple(snaps), NAMES, torch.zeros(182), torch.ones(182) * 1.0 + 0.5, "synthetic"), sealed


def tiny_cfg(base: dict) -> dict:
    cfg = {k: (dict(v) if isinstance(v, dict) else v) for k, v in base.items()}
    cfg["methods"].update(ssl_epochs=1, dgi_epochs=1, adapt_epochs=1, downstream_epochs=3, gnn_epochs=2,
                          rf_estimators=5, xgb_estimators=5, dgi_rf_estimators=5, mlp_hidden=[8], mlp_lr=[0.01], mlp_wd=[0.0], cpu_jobs=1)
    return cfg
