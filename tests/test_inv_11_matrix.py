"""Invariante 11: o matrix.yaml expande para exatamente 290 células únicas; plano cobre todas."""
from pathlib import Path

import yaml

from elab.runner.cells import expand, group_key
from elab.runner.plan import make_plan

EXP = Path(__file__).resolve().parents[1] / "experiments" / "s003"


def test_expansion_and_families():
    cells = expand(EXP / "matrix.yaml")
    assert len(cells) == 290
    count = {}
    for c in cells:
        count[c.family] = count.get(c.family, 0) + 1
    assert count == {"main": 180, "features": 60, "representation": 5, "ablation": 20, "reverse_edges": 5, "adaptation": 20}


def test_plan_covers_every_cell_once_and_shares_pretrain():
    cfg = yaml.safe_load((EXP / "config.yaml").read_text())
    plan = make_plan("t", EXP / "matrix.yaml", cfg["methods"], shards=12, hints=cfg["execution"]["cost_hints"], machines=cfg["execution"]["machines"])
    keys = [k for s in plan["shards"] for k in s["cells"]]
    assert sorted(keys) == sorted(plan["cells"]) and len(keys) == 290
    cells = {c.key: c for c in expand(EXP / "matrix.yaml")}
    main = cells["main:s003_txgcl|base:x182:0.01:11"]
    h_only = cells["representation:s003_txgcl|h_only:x182:0.01:11"]
    main_100 = cells["main:s003_txgcl|base:x182:1:11"]
    no_knn = cells["ablation:s003_txgcl|no_knn:x182:0.01:11"]
    g = lambda c: group_key(c, cfg["methods"])
    assert g(main) == g(main_100)          # a fração não muda o pré-treino
    assert g(main) != g(no_knn)
    # h_only muda só o downstream: mesmo pré-treino
    from elab.runner.cells import pretrain_spec
    assert pretrain_spec(main, cfg["methods"]) == pretrain_spec(h_only, cfg["methods"])


def test_adaptation_shares_group_with_static_benchmark():
    cfg = yaml.safe_load((EXP / "config.yaml").read_text())
    cells = {c.key: c for c in expand(EXP / "matrix.yaml")}
    for method in ("s003_txgcl", "gcpal"):
        static = cells[f"main:{method}|base:x182:0.05:23"]
        adapt = cells[f"adaptation:{method}|causal_adapt:x182:0.05:23"]
        assert group_key(static, cfg["methods"]) == group_key(adapt, cfg["methods"])


def test_static_assignment_gives_each_path_one_machine():
    from elab.runner.plan import runbook
    cfg = yaml.safe_load((EXP / "config.yaml").read_text())
    machines = cfg["execution"]["machines"]
    plan = make_plan("t", EXP / "matrix.yaml", cfg["methods"], shards=12, hints=cfg["execution"]["cost_hints"], machines=machines)
    owner = {}
    for s in plan["shards"]:
        assert s["machine"] in machines
        for k in s["cells"]:
            assert plan["cells"][k]["slug"] not in owner   # cada pasta de célula tem um único dono
            owner[plan["cells"][k]["slug"]] = s["machine"]
    assert set(owner.values()) == set(machines)
    for m in machines:                                      # cada máquina começa pela prioridade 1
        assert [s for s in plan["shards"] if s["machine"] == m][0]["tier"] == 1
    loads = [sum(s["cost"] for s in plan["shards"] if s["machine"] == m) for m in machines]
    assert max(loads) <= 1.5 * min(loads)
    text = runbook(plan, "s003")
    assert all(f"--shard {s['id']}" in text for s in plan["shards"])


def test_smoke_projection_counts_adaptation_inside_shared_groups():
    from elab.runner.smoke import project
    cfg = yaml.safe_load((EXP / "config.yaml").read_text())
    pre = {"seconds": 3.0, "epochs": 3, "cached": False}
    measured = [
        {"cell": "main:s003_txgcl|base:x182:0.01:11", "wall_s": 5.0, "timings": {}, "pretrain": pre},
        {"cell": "adaptation:s003_txgcl|causal_adapt:x182:0.01:11", "wall_s": 46.0,
         "timings": {"adaptation_s": 45.0}, "pretrain": {**pre, "cached": True}},
    ]
    p = project(measured, expand(EXP / "matrix.yaml"), cfg)
    # 20 células × 15 passos × (adapt_epochs × 1 s/época × janela média ≥ 1 + refit ≥ 0): só a parte do SSL
    expected = 20 * 15 * cfg["methods"]["adapt_epochs"] * 1.0 / 3600
    assert expected <= p["by_family_hours"]["adaptation"] <= 20 * 15 * (cfg["methods"]["adapt_epochs"] * 1.5 + 45) / 3600
