"""Execução de uma célula: pré-treino (cache) → fit → scores de teste → adaptação/robustez → artefatos.

Nenhum rótulo de 35–49 é lido aqui: os snapshots de teste chegam com `labels=None`.
`cell.json` é gravado por último e marca a célula como concluída (permite retomada).
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from elab.data.prepare import Prepared, Snapshot, feature_blocks, feature_columns, test_order_digest
from elab.methods.base import Ctx, Task
from elab.methods.registry import PRETRAIN_EPOCHS_KEY, get
from elab.robustness import dust, noise
from elab.runner.cells import Cell
from elab.splits import build_budget, dev_labels

CODE_VERSION = "s003-v2.1"


def select(snapshots: list[Snapshot], columns: torch.Tensor, device: torch.device, *, keep_labels: bool) -> list[Snapshot]:
    return [Snapshot(s.step, s.tx_ids, s.x[:, columns].to(device), s.edge_index.to(device),
                     s.labels.to(device) if keep_labels and s.labels is not None else None) for s in snapshots]


def build_task(prepared: Prepared, feature_set: str, device: torch.device) -> Task:
    columns = feature_columns(feature_set)
    dev = select(prepared.dev, columns, device, keep_labels=True)
    test = select(prepared.test, columns, device, keep_labels=False)
    return Task(dev, test, torch.cat([s.labels for s in dev]), [tx for s in dev for tx in s.tx_ids],
                feature_blocks(feature_set), int(columns.numel()))


def budget_ctx(task: Task, prepared: Prepared, cell: Cell, cfg: dict, device: torch.device) -> tuple[Ctx, dict]:
    budget = build_budget(dev_labels(prepared.dev), seed=cell.seed, fraction=cell.fraction)
    position = {tx: i for i, tx in enumerate(task.dev_ids)}
    def idx(ids):
        return torch.tensor(sorted(position[t] for t in ids), dtype=torch.long, device=device)
    ctx = Ctx(cell.seed, device, cfg, idx(budget.fit_ids), idx(budget.validation_ids), idx(budget.refit_ids))
    info = {"digest": budget.digest, "fit": len(budget.fit_ids), "validation": len(budget.validation_ids),
            "fit_illicit": int(task.labels[ctx.fit].sum()), "validation_illicit": int(task.labels[ctx.val].sum())}
    return ctx, info


def norm_digest(prepared: Prepared) -> str:
    """Hash do z-score efetivamente usado (detecta diferença de ponto flutuante entre máquinas)."""
    return hashlib.sha256(prepared.center.numpy().tobytes() + prepared.scale.numpy().tobytes()).hexdigest()[:16]


class PretrainCache:
    def __init__(self, root: Path) -> None:
        self.root = root

    def key(self, spec: dict, seed: int, data_digest: str) -> str:
        payload = json.dumps({"spec": spec, "seed": seed, "data": data_digest, "code": CODE_VERSION}, sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:24]

    def get_or_train(self, key: str, train):
        path = self.root / f"{key}.pt"
        if path.exists():
            payload = torch.load(path, map_location="cpu", weights_only=False)
            return payload["state"], True, payload["seconds"]
        start = time.perf_counter()
        state = train()
        seconds = time.perf_counter() - start
        self.root.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"state": state, "seconds": seconds}, tmp)
        tmp.replace(path)
        return state, False, seconds


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_cell(cell: Cell, prepared: Prepared, exp_cfg: dict, *, device: torch.device, run_dir: Path,
             cache: PretrainCache, machine: dict, revision: dict, cfg_overrides: dict | None = None) -> dict:
    out_dir = run_dir / "cells" / cell.slug
    if (out_dir / "cell.json").exists():
        return json.loads((out_dir / "cell.json").read_text())
    started = time.perf_counter()
    cfg = {**cell.cfg(exp_cfg["methods"]), **(cfg_overrides or {})}
    method = get(cell.method)
    task = build_task(prepared, cell.features, device)
    ctx, budget_info = budget_ctx(task, prepared, cell, cfg, device)
    columns = feature_columns(cell.features)
    timings, pretrain_info, diag = {}, None, None

    state = h_dev = h_test = None
    spec = method.pretrain_spec(cfg)
    if spec is not None:
        epochs = cfg[PRETRAIN_EPOCHS_KEY[cell.method]]
        key = cache.key(spec, cell.seed, prepared.data_digest)
        state, cached, seconds = cache.get_or_train(key, lambda: method.pretrain(task, ctx, snapshots=task.dev, epochs=epochs))
        h_dev, h_test = method.embed(state, task.dev, task, ctx), method.embed(state, task.test, task, ctx)
        diag = method.diagnostics(h_dev, task, ctx)
        pretrain_info = {"key": key, "cached": cached, "seconds": round(seconds, 2), "epochs": epochs,
                         "final_loss": state["losses"][-1] if state.get("losses") else None}

    t0 = time.perf_counter()
    fitted = method.fit(task, h_dev, ctx)
    _sync(device)
    timings["fit_s"] = round(time.perf_counter() - t0, 2)
    arrays, step_thresholds = {}, None

    if cell.adaptation:
        t0 = time.perf_counter()
        parts, step_thresholds, current = [], {}, state
        for snap in task.test:
            window = task.dev + [s for s in task.test if s.step <= snap.step]
            current = method.pretrain(task, ctx, snapshots=window, state=current, epochs=cfg["adapt_epochs"])
            fitted_t = method.fit(task, method.embed(current, task.dev, task, ctx), ctx)
            parts.append(method.predict(fitted_t, [snap], method.embed(current, [snap], task, ctx), ctx))
            step_thresholds[snap.step] = fitted_t.threshold
        arrays["scores"] = np.concatenate(parts)
        timings["adaptation_s"] = round(time.perf_counter() - t0, 2)
    else:
        arrays["scores"] = method.predict(fitted, task.test, h_test, ctx)

    rob = exp_cfg["robustness"]
    if not cell.adaptation and cell.family in rob["families"] and cell.fraction in rob["fractions"]:
        t0 = time.perf_counter()
        variants = [(f"dust_{k}", lambda k=k: dust(prepared, prepared.test, k=k, dust_btc=rob["dust_btc"], output_bytes=rob["dust_output_bytes"])) for k in rob["dust_k"]]
        if cell.features == "x182":  # o ruído (b) só existe quando o bloco de agregados está em X
            variants += [(f"noise_{s:g}", lambda s=s: noise(prepared.test, sigma=s, seed=cell.seed)) for s in rob["noise_sigma"]]
        for name, make in variants:
            snaps = select(make(), columns, device, keep_labels=False)
            h = method.embed(state, snaps, task, ctx) if state is not None else None
            arrays[name] = method.predict(fitted, snaps, h, ctx)
        timings["robustness_s"] = round(time.perf_counter() - t0, 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "scores.npz", **{k: np.asarray(v, dtype=np.float16) for k, v in arrays.items()})
    timings["total_s"] = round(time.perf_counter() - started, 2)
    record = {
        "cell": cell.key, "family": cell.family, "method": cell.method, "variant": cell.variant,
        "features": cell.features, "fraction": cell.fraction, "seed": cell.seed, "overrides": dict(cell.overrides),
        "threshold": fitted.threshold, "step_thresholds": step_thresholds,
        "validation": {"f1_illicit": fitted.val_f1, "mcc": fitted.val_mcc}, "hparams": fitted.hparams,
        "budget": budget_info, "pretrain": pretrain_info, "diagnostics": diag, "arrays": sorted(arrays),
        "timings": timings, "device": str(device), "machine": machine, "revision": revision,
        "code_version": CODE_VERSION, "data_digest": prepared.data_digest, "norm_digest": norm_digest(prepared), "test_order_digest": test_order_digest(prepared),
        "cfg_digest": hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16],
        "cfg_overrides": cfg_overrides or {},
    }
    tmp = out_dir / "cell.json.tmp"
    tmp.write_text(json.dumps(record, indent=2, default=str))
    tmp.replace(out_dir / "cell.json")
    return record
