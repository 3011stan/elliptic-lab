"""Avaliação no teste (35–49): exige as 290 células concluídas e libera os rótulos UMA vez.

Saídas em `<run>/evaluation/`: cells.csv (uma linha por célula), per_step.csv e robustness.csv.
Robustez: cenário "só ilícitas perturbadas" = score perturbado nas ilícitas, limpo nas demais.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from elab.data.prepare import test_order, test_order_digest
from elab.data.sealed import unseal
from elab.metrics import binary, yield_at
from elab.runner.plan import load_plan


def _threshold_vector(record: dict, steps: np.ndarray) -> np.ndarray:
    if record.get("step_thresholds"):
        table = {int(k): v for k, v in record["step_thresholds"].items()}
        return np.array([table[int(s)] for s in steps])
    return np.full(len(steps), record["threshold"])


def evaluate(run_dir: Path, prepared_dir: str, cfg: dict, prepared) -> str:
    plan = load_plan(run_dir)
    records = {}
    for key, meta in plan["cells"].items():
        path = run_dir / "cells" / meta["slug"] / "cell.json"
        if not path.exists():
            raise RuntimeError(f"célula não concluída: {key} (o unseal exige a matriz completa)")
        records[key] = json.loads(path.read_text())
    digest = test_order_digest(prepared)
    if any(r["test_order_digest"] != digest for r in records.values()):
        raise RuntimeError("ordem de teste diverge dos dados preparados")
    norms = {r["norm_digest"] for r in records.values()}
    if len(norms) > 1:
        raise RuntimeError(f"máquinas usaram normalizações diferentes: {sorted(norms)}")

    labels = unseal(prepared_dir, run_dir, reason=f"evaluate {plan['run_id']}")
    order = test_order(prepared)
    steps = np.array([st for st, _ in order])
    y_all = np.array([labels.get(st, {}).get(tx, -1) for st, tx in order])
    known = y_all >= 0
    ev = cfg["evaluation"]
    pre = (steps >= ev["pre_shock_steps"][0]) & (steps <= ev["pre_shock_steps"][1])
    post = (steps >= ev["post_shock_steps"][0]) & (steps <= ev["post_shock_steps"][1])

    rows, step_rows, rob_rows = [], [], []
    for key, r in records.items():
        arrays = np.load(run_dir / "cells" / plan["cells"][key]["slug"] / "scores.npz")
        scores = arrays["scores"].astype(np.float32)
        thr = _threshold_vector(r, steps)
        pred_ok = lambda mask: binary(y_all[mask & known], scores[mask & known], thr[mask & known])
        overall, pre_m, post_m = pred_ok(np.ones_like(known)), pred_ok(pre), pred_ok(post)
        yields = {}
        for k in ev["yield_k"]:
            per = [yield_at(y_all[(steps == s) & known], scores[(steps == s) & known], k) for s in np.unique(steps)]
            yields[f"yield_{k:g}"] = float(np.mean(per))
        row = {"cell": key, "family": r["family"], "method": r["method"], "variant": r["variant"], "features": r["features"],
               "fraction": r["fraction"], "seed": r["seed"], **{f"test_{k}": v for k, v in overall.items()},
               **{f"pre_{k}": pre_m[k] for k in ("f1", "mcc", "recall")}, **{f"post_{k}": post_m[k] for k in ("f1", "mcc", "recall")},
               **yields, "val_f1": r["validation"]["f1_illicit"], "val_mcc": r["validation"]["mcc"]}
        if r.get("diagnostics"):
            row.update({f"diag_{k}": v for k, v in r["diagnostics"].items()})
        rows.append(row)
        for s in np.unique(steps):
            m = (steps == s) & known
            b = binary(y_all[m], scores[m], thr[m])
            step_rows.append({"cell": key, "step": int(s), "f1": b["f1"], "recall": b["recall"], "precision": b["precision"], "support_illicit": b["support_illicit"]})
        for name in arrays.files:
            if name == "scores":
                continue
            perturbed = arrays[name].astype(np.float32)
            composed = np.where(y_all == 1, perturbed, scores)
            b = binary(y_all[known], composed[known], thr[known])
            rob_rows.append({"cell": key, "perturbation": name, "f1": b["f1"], "recall": b["recall"],
                             "delta_f1": b["f1"] - overall["f1"], "delta_recall": b["recall"] - overall["recall"]})
    out = run_dir / "evaluation"
    out.mkdir(exist_ok=True)
    machines = {}
    for r in records.values():
        spec = json.dumps(r["machine"]["spec"], sort_keys=True)
        machines.setdefault(spec, {"spec": r["machine"]["spec"], "labels": set(), "cells": 0})
        machines[spec]["labels"].add(r["machine"]["label"])
        machines[spec]["cells"] += 1
    (out / "machines.json").write_text(json.dumps(
        [{**m, "labels": sorted(m["labels"])} for m in machines.values()], indent=2))
    pl.DataFrame(rows).write_csv(out / "cells.csv")
    pl.DataFrame(step_rows).write_csv(out / "per_step.csv")
    if rob_rows:
        pl.DataFrame(rob_rows).write_csv(out / "robustness.csv")
    return f"avaliadas {len(rows)} células -> {out}"
