"""Smoke: roda uma célula representativa de cada tipo pelo MESMO caminho da matriz, com poucas
épocas de pré-treino, mede tempos e projeta a duração do plano completo por shard e por máquina.

Escala: o tempo de pré-treino é linear nas épocas; downstream, GNNs e robustez rodam com o
config completo (não são reduzidos). Os artefatos ficam em `artifacts/smoke/` (fora do git).
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import time

from elab.methods.registry import PRETRAIN_EPOCHS_KEY
from elab.runner.cells import Cell, expand, group_key
from elab.runner.env import device, git_revision, machine
from elab.runner.execute import PretrainCache, run_cell

SMOKE_EPOCHS = {"ssl_epochs": 3, "dgi_epochs": 5, "adapt_epochs": 1}
PICK = [
    ("main", "mlp_x", 0.01), ("main", "random_forest", 0.01), ("main", "xgboost", 0.01),
    ("main", "random_forest", 1.0), ("main", "xgboost", 1.0), ("main", "mlp_x", 1.0),
    ("main", "gcn", 0.01), ("main", "graphsage", 0.01), ("main", "gin", 1.0),
    ("main", "inspection_l_dgi", 0.01), ("main", "gcpal", 0.01), ("main", "s003_txgcl", 0.01),
    ("features", "s003_txgcl", 0.01), ("ablation", "s003_txgcl", 0.01), ("reverse_edges", "s003_txgcl", 0.01),
    ("adaptation", "s003_txgcl", 0.01),
]


def _choose(cells: list[Cell]) -> list[Cell]:
    chosen = []
    for family, method, fraction in PICK:
        match = [c for c in cells if c.family == family and c.method == method and c.fraction == fraction and c.seed == 11]
        if family == "ablation":
            match = [c for c in match if c.variant == "random_groups"]
        if match:
            chosen.append(match[0])
    return chosen


def smoke(exp_dir: Path, cfg: dict, prepared, *, device_name: str, out_root: Path) -> dict:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = out_root / stamp
    dev, mach, revision = device(device_name), machine(), git_revision(exp_dir.parents[1])
    cache = PretrainCache(run_dir / "cache")
    cells = expand(exp_dir / "matrix.yaml")
    measured = []
    for cell in _choose(cells):
        t0 = time.perf_counter()
        rec = run_cell(cell, prepared, cfg, device=dev, run_dir=run_dir, cache=cache, machine=mach,
                       revision=revision, cfg_overrides=dict(SMOKE_EPOCHS))
        measured.append({"cell": cell.key, "wall_s": round(time.perf_counter() - t0, 2), "timings": rec["timings"],
                         "pretrain": rec["pretrain"], "val_f1": rec["validation"]["f1_illicit"]})
        print(f"smoke {cell.key}: {measured[-1]['wall_s']}s", flush=True)
    return {"created_at": stamp, "machine": mach, "revision": revision, "device": str(dev),
            "smoke_epochs": SMOKE_EPOCHS, "measured": measured, "projection": project(measured, cells, cfg)}


def project(measured: list[dict], cells: list[Cell], cfg: dict) -> dict:
    """Projeta a matriz completa a partir das células medidas (reaproveitável sobre um smoke salvo)."""
    # Custos unitários medidos.
    per_epoch, post_cost, adapt_per_step = {}, {}, None
    for m in measured:
        method = m["cell"].split(":")[1].split("|")[0]
        family = m["cell"].split(":")[0]
        pre = m["pretrain"]
        if pre and not pre["cached"] and family != "adaptation":
            per_epoch[method] = pre["seconds"] / pre["epochs"]
        rest = m["wall_s"] - (pre["seconds"] if pre and not pre["cached"] else 0.0) - m["timings"].get("adaptation_s", 0.0)
        post_cost.setdefault(method, []).append(rest)
        if family == "adaptation":
            adapt_per_step = m["timings"]["adaptation_s"] / 15  # medido com SMOKE_EPOCHS["adapt_epochs"]
    post = {k: max(v) for k, v in post_cost.items()}  # conservador: o pior caso medido por método

    groups = defaultdict(list)
    for c in cells:
        groups[group_key(c, cfg["methods"])].append(c)
    # Por grupo: um pré-treino + o custo de cada célula. A adaptação divide o grupo com o benchmark
    # estático, então o custo dela é somado por célula (não pelo primeiro membro do grupo).
    group_seconds, fam = {}, defaultdict(float)
    for key, members in groups.items():
        m = members[0].method
        pretrain = per_epoch.get(m, per_epoch.get("s003_txgcl", 0.0)) * cfg["methods"][PRETRAIN_EPOCHS_KEY[m]] if m in PRETRAIN_EPOCHS_KEY else 0.0
        # Passo da adaptação = continuação do SSL (escala com as épocas, com a janela 1..t e com o
        # custo por época do método) + refit do MLP e embeddings (uma vez por passo, não escala).
        window = sum((34 + i) / 34 for i in range(1, 16)) / 15
        ssl_step = per_epoch.get(m, per_epoch.get("s003_txgcl", 0.0)) * window
        refit_step = max(0.0, (adapt_per_step or 0.0) - per_epoch.get("s003_txgcl", 0.0) * window * SMOKE_EPOCHS["adapt_epochs"])
        seconds = pretrain
        fam[members[0].family] += pretrain / 3600
        for c in members:
            cost = post.get(c.method, 0.0)
            if c.adaptation and adapt_per_step is not None:
                cost += 15 * (cfg["methods"]["adapt_epochs"] * ssl_step + refit_step)
            seconds += cost
            fam[c.family] += cost / 3600
        group_seconds[key] = seconds
    total_h = sum(group_seconds.values()) / 3600
    return {
        "total_gpu_hours": round(total_h, 2), "per_machine_hours_3": round(total_h / 3, 2),
        "pretrain_s_per_epoch": {k: round(v, 3) for k, v in per_epoch.items()},
        "post_pretrain_s_per_cell": {k: round(v, 1) for k, v in post.items()},
        "adaptation_s_per_step_smoke": round(adapt_per_step, 3) if adapt_per_step else None,
        "by_family_hours": {k: round(v, 2) for k, v in sorted(fam.items())},
        "group_seconds": {k: round(v, 1) for k, v in group_seconds.items()},
    }
