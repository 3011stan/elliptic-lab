"""CLI `elab`. Comandos: prepare, plan, runbook, status, run, smoke, evaluate, report.

Variáveis de ambiente: ELAB_DATA_ROOT (CSVs originais), ELAB_PREPARED (dados preparados),
ELAB_MACHINE (rótulo da máquina, ex.: lab-a; nunca IP/hostname).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
RESULTS = ROOT / "results"


def _exp(name: str) -> tuple[Path, dict]:
    d = EXPERIMENTS / name
    return d, yaml.safe_load((d / "config.yaml").read_text())


def _run_dir(experiment: str, run_id: str) -> Path:
    return RESULTS / experiment / run_id


def _prepared(args):
    from elab.data.prepare import load
    path = args.prepared or os.environ.get("ELAB_PREPARED")
    if not path:
        sys.exit("defina --prepared ou ELAB_PREPARED")
    return load(path)


def cmd_prepare(args):
    from elab.data.prepare import prepare, save
    root = args.data_root or os.environ.get("ELAB_DATA_ROOT")
    if not root:
        sys.exit("defina --data-root ou ELAB_DATA_ROOT")
    out = save(*prepare(root), args.out)
    print(json.dumps({"prepared": str(out), **json.loads((out / "manifest.json").read_text())}, indent=2))


def cmd_plan(args):
    from elab.runner.env import git_revision
    from elab.runner.plan import make_plan, runbook
    exp_dir, cfg = _exp(args.experiment)
    run_dir = _run_dir(args.experiment, args.run_id)
    if (run_dir / "plan.json").exists():
        sys.exit(f"plano já existe: {run_dir / 'plan.json'}")
    revision = git_revision(ROOT)
    if revision["dirty"] or not revision["commit"]:
        sys.exit("faça commit de src/ e experiments/ antes de gerar o plano: o plano fixa a versão do código")
    plan = make_plan(args.run_id, exp_dir / "matrix.yaml", cfg["methods"], shards=cfg["execution"]["shards"],
                     hints=cfg["execution"]["cost_hints"], machines=cfg["execution"]["machines"], revision=revision)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "plan.json").write_text(json.dumps(plan, indent=2))
    (run_dir / "RUNBOOK.md").write_text(runbook(plan, args.experiment))
    print(f"{len(plan['cells'])} células em {len(plan['shards'])} shards -> {run_dir / 'plan.json'}")
    print(f"roteiro por máquina -> {run_dir / 'RUNBOOK.md'}")


def cmd_runbook(args):
    from elab.runner.plan import load_plan, runbook
    print(runbook(load_plan(_run_dir(args.experiment, args.run_id)), args.experiment))


def cmd_status(args):
    from elab.runner.plan import status
    rows = status(_run_dir(args.experiment, args.run_id))
    for r in rows:
        state = "concluído" if r["done"] else ("em andamento/parcial" if r["finished"] else "pendente")
        print(f"shard {r['shard']} {r['machine']:<6} tier {r['tier']} | {r['finished']:>3}/{r['cells']:<3} | "
              f"custo {r['cost']:>7} | {state}")
    done = sum(r["finished"] for r in rows)
    print(f"total: {done}/{sum(r['cells'] for r in rows)} células")


def cmd_run(args):
    import torch
    from elab.methods import registry  # noqa: F401  (valida importações cedo)
    from elab.runner.cells import expand
    from elab.runner.env import code_changed_since, device, git_revision, machine
    from elab.runner.execute import PretrainCache, run_cell
    from elab.runner.plan import load_plan
    exp_dir, cfg = _exp(args.experiment)
    run_dir = _run_dir(args.experiment, args.run_id)
    revision = git_revision(ROOT)
    if revision["dirty"] and not args.allow_dirty:
        sys.exit("árvore com mudanças em src/ ou experiments/: faça commit antes de rodar (ou --allow-dirty)")
    plan = load_plan(run_dir)
    planned = (plan.get("revision") or {}).get("commit")
    if planned and code_changed_since(ROOT, planned) and not args.allow_dirty:
        sys.exit(f"o código mudou desde o plano ({planned[:10]}): todas as máquinas devem rodar a mesma versão")
    shard = next((s for s in plan["shards"] if s["id"] == args.shard), None)
    if shard is None:
        sys.exit(f"shard {args.shard} não existe no plano")
    mach = machine()
    if mach["label"] != shard["machine"] and not args.takeover:
        sys.exit(f"o shard {args.shard} pertence a {shard['machine']}, mas ELAB_MACHINE={mach['label']} "
                 "(use --takeover só se aquela máquina caiu e você assumiu o shard)")
    cells = {c.key: c for c in expand(exp_dir / "matrix.yaml")}
    prepared, dev = _prepared(args), device(args.device)
    if prepared.data_digest != cfg["data"]["expected_digest"]:
        sys.exit(f"dados preparados com digest inesperado: {prepared.data_digest}")
    torch.backends.cudnn.benchmark = False
    cache = PretrainCache(Path(args.cache))
    started = time.perf_counter()
    for i, key in enumerate(shard["cells"], start=1):
        t0 = time.perf_counter()
        record = run_cell(cells[key], prepared, cfg, device=dev, run_dir=run_dir, cache=cache, machine=mach, revision=revision)
        print(f"[{i}/{len(shard['cells'])}] {key}  val_f1={record['validation']['f1_illicit']:.3f}  "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
    out = run_dir / "shards" / f"shard-{args.shard}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"shard": args.shard, "machine": mach, "assigned_to": shard["machine"], "revision": revision,
                               "finished_at": datetime.now(timezone.utc).isoformat(),
                               "seconds": round(time.perf_counter() - started, 1)}, indent=2))


def cmd_smoke(args):
    from elab.runner.smoke import smoke
    exp_dir, cfg = _exp(args.experiment)
    prepared = _prepared(args)
    if prepared.data_digest != cfg["data"]["expected_digest"]:
        sys.exit(f"dados preparados com digest inesperado: {prepared.data_digest}")
    report = smoke(exp_dir, cfg, prepared, device_name=args.device, out_root=Path(args.out))
    target = RESULTS / args.experiment / "smoke" / f"{report['machine']['label']}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report["projection"], indent=2))
    print(f"relatório: {target}")


def cmd_evaluate(args):
    from elab.evaluate import evaluate
    _, cfg = _exp(args.experiment)
    path = args.prepared or os.environ.get("ELAB_PREPARED")
    print(evaluate(_run_dir(args.experiment, args.run_id), path, cfg, _prepared(args)))


def cmd_report(args):
    from elab.report import report
    _, cfg = _exp(args.experiment)
    print(report(_run_dir(args.experiment, args.run_id), cfg))


def main(argv=None):
    p = argparse.ArgumentParser(prog="elab")
    p.add_argument("--experiment", default="s003")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare"); s.add_argument("--data-root"); s.add_argument("--out", default="artifacts/prepared"); s.set_defaults(f=cmd_prepare)
    for name, f in (("plan", cmd_plan), ("runbook", cmd_runbook), ("status", cmd_status), ("run", cmd_run), ("evaluate", cmd_evaluate), ("report", cmd_report)):
        s = sub.add_parser(name); s.add_argument("--run-id", required=True); s.set_defaults(f=f)
        if name in ("run", "evaluate"):
            s.add_argument("--prepared")
        if name == "run":
            s.add_argument("--shard", required=True); s.add_argument("--device", default="auto")
            s.add_argument("--cache", default="artifacts/cache/pretrain"); s.add_argument("--allow-dirty", action="store_true")
            s.add_argument("--takeover", action="store_true")
    s = sub.add_parser("smoke"); s.add_argument("--prepared"); s.add_argument("--device", default="auto"); s.add_argument("--out", default="artifacts/smoke"); s.set_defaults(f=cmd_smoke)
    args = p.parse_args(argv)
    args.f(args)


if __name__ == "__main__":
    main()
