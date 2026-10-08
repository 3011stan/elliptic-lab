"""Plano de execução distribuída via git.

Layout de uma execução (`results/s003/<run_id>/`, versionado):
  plan.json                     células, grupos, shards e a máquina de cada shard (imutável)
  RUNBOOK.md                    comandos, por máquina e na ordem, gerados junto com o plano
  shards/shard-XX.json          shard concluído (tempos, máquina, commit)
  cells/<slug>/cell.json        metadados e métricas de validação da célula
  cells/<slug>/scores.npz       scores de teste (e perturbados), na ordem canônica
  UNSEALED.json, evaluation/, report.*   depois do evaluate (uma vez)

Shards de prioridade 1 (main 1–5%, features, ablation) vêm antes; dentro de cada nível, os
grupos são distribuídos pelo maior custo primeiro (LPT) para equilibrar os shards.

Cada shard é atribuído a UMA máquina no próprio plano (sem reserva dinâmica). Cada máquina só
cria arquivos novos em caminhos exclusivos dos seus shards, então `git pull --rebase` nunca
encontra conflito de conteúdo.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from elab.runner.cells import Cell, expand, group_key


def priority(cell: Cell) -> int:
    if cell.family in ("main",) and cell.fraction <= 0.05:
        return 1
    if cell.family in ("features", "ablation", "representation"):
        return 1
    return 2


def cell_cost(cell: Cell, hints: dict) -> float:
    return float(hints.get(cell.method, 1.0)) * (hints.get("adaptation_factor", 1.0) if cell.adaptation else 1.0)


def group_cost(cells: list[Cell], hints: dict) -> float:
    pretrain = float(hints.get(f"pretrain:{cells[0].method}", 0.0))
    adapt = sum(1 for c in cells if c.adaptation) * pretrain * hints.get("adaptation_factor", 1.0)
    return pretrain + adapt + sum(cell_cost(c, hints) for c in cells)


def assign(plan_shards: list[dict], machines: list[str]) -> None:
    """Na ordem do plano (prioridade 1 antes), cada shard vai para a máquina com menor carga."""
    load = {m: 0.0 for m in machines}
    for shard in plan_shards:
        target = min(machines, key=lambda m: (load[m], machines.index(m)))
        shard["machine"] = target
        load[target] += shard["cost"]


def make_plan(run_id: str, matrix_path: str | Path, base_cfg: dict, *, shards: int, hints: dict,
              machines: list[str], revision: dict | None = None) -> dict:
    cells = expand(matrix_path)
    groups: dict[str, list[Cell]] = defaultdict(list)
    for c in cells:
        groups[group_key(c, base_cfg)].append(c)
    plan_shards = []
    for tier in (1, 2):
        tier_groups = [(k, v) for k, v in groups.items() if min(priority(c) for c in v) == tier]
        if not tier_groups:
            continue
        n = max(1, round(shards * len(tier_groups) / len(groups)))
        bins = [{"groups": [], "cost": 0.0, "tier": tier} for _ in range(n)]
        for key, members in sorted(tier_groups, key=lambda kv: -group_cost(kv[1], hints)):
            target = min(bins, key=lambda b: b["cost"])
            target["groups"].append(key)
            target["cost"] += group_cost(members, hints)
        plan_shards.extend(b for b in bins if b["groups"])
    for i, shard in enumerate(plan_shards, start=1):
        shard["id"] = f"{i:02d}"
        shard["cells"] = [c.key for g in shard["groups"] for c in groups[g]]
    assign(plan_shards, machines)
    return {
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "revision": revision,
        "machines": machines,
        "cells": {c.key: {"slug": c.slug, "group": group_key(c, base_cfg)} for c in cells},
        "shards": plan_shards,
    }


def load_plan(run_dir: Path) -> dict:
    return json.loads((run_dir / "plan.json").read_text())


def status(run_dir: Path) -> list[dict]:
    plan = load_plan(run_dir)
    rows = []
    for shard in plan["shards"]:
        sid = shard["id"]
        done = run_dir / "shards" / f"shard-{sid}.json"
        finished = sum((run_dir / "cells" / plan["cells"][k]["slug"] / "cell.json").exists() for k in shard["cells"])
        rows.append({"shard": sid, "tier": shard["tier"], "machine": shard["machine"], "cells": len(shard["cells"]),
                     "finished": finished, "done": done.exists(), "cost": round(shard["cost"], 1)})
    return rows


def runbook(plan: dict, experiment: str) -> str:
    """Roteiro manual: por máquina, os shards na ordem, cada um seguido da publicação."""
    run = plan["run_id"]
    lines = [f"# Roteiro da execução {run}", "",
             f"Código fixado no commit `{(plan.get('revision') or {}).get('commit')}`. "
             "As máquinas rodam em paralelo; dentro de cada máquina, um shard por vez, na ordem.", "",
             "Em cada máquina, antes do primeiro shard: `git pull` e `export ELAB_MACHINE=<rótulo>`.", ""]
    for m in plan["machines"]:
        mine = [s for s in plan["shards"] if s["machine"] == m]
        lines += [f"## {m} ({len(mine)} shards, custo {sum(s['cost'] for s in mine):.0f})", ""]
        for i, s in enumerate(mine, start=1):
            lines += [f"### {m} · passo {i}: shard {s['id']} (prioridade {s['tier']}, {len(s['cells'])} células, custo {s['cost']:.0f})", "",
                      "```bash",
                      f"elab run --run-id {run} --shard {s['id']}",
                      f"git add results/{experiment}/{run}",
                      f'git commit -m "run({experiment}): {run} shard {s["id"]} ({m})"',
                      "git pull --rebase && git push",
                      "```", ""]
    return "\n".join(lines)
