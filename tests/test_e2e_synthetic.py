"""Ponta a ponta em dados sintéticos: plano → 290 células → evaluate (unseal único) → report.

Lento (alguns minutos); rode com `pytest -m e2e`.
"""
from pathlib import Path
import json

import pytest
import torch
import yaml

from elab.data.prepare import save, test_order_digest
from elab.evaluate import evaluate
from elab.report import report
from elab.runner.cells import expand
from elab.runner.execute import PretrainCache, run_cell
from elab.runner.plan import make_plan
from tests.synthetic import make, tiny_cfg

EXP = Path(__file__).resolve().parents[1] / "experiments" / "s003"
pytestmark = pytest.mark.e2e


def test_full_pipeline(tmp_path):
    cfg = tiny_cfg(yaml.safe_load((EXP / "config.yaml").read_text()))
    prepared, sealed = make(n=30)
    prep_dir = save(prepared, sealed, tmp_path / "prep")
    run_dir = tmp_path / "results" / "e2e"
    plan = make_plan("e2e", EXP / "matrix.yaml", cfg["methods"], shards=4, hints=cfg["execution"]["cost_hints"], machines=cfg["execution"]["machines"])
    run_dir.mkdir(parents=True)
    (run_dir / "plan.json").write_text(json.dumps(plan))
    cells = {c.key: c for c in expand(EXP / "matrix.yaml")}
    cache = PretrainCache(tmp_path / "cache")
    for shard in plan["shards"]:
        for key in shard["cells"]:
            run_cell(cells[key], prepared, cfg, device=torch.device("cpu"), run_dir=run_dir, cache=cache,
                     machine={"label": "t", "spec": {}}, revision={"commit": None, "dirty": True})
    assert "avaliadas 290" in evaluate(run_dir, str(prep_dir), cfg, prepared)
    assert (run_dir / "UNSEALED.json").exists()
    report(run_dir, cfg)
    data = json.loads((run_dir / "report.json").read_text())
    assert len(data["primary"]) == 12  # 3 comparações × 2 frações × 2 métricas
    assert {"H1_baselines", "H3_masking", "components", "H4_adaptation", "H5_robustness", "H5_summary",
            "reverse_edges", "representation"} <= set(data["secondary"])
    sec = data["secondary"]
    assert len(sec["H1_baselines"]) == 6 * 2 * 2 and len(sec["H3_masking"]) == 2 * 2 and len(sec["components"]) == 2 * 2
    # H5: dust k∈{1,2,3} em x182 e x110 + ruído σ∈{0,1;0,5;1,0} só em x182, × 2 frações, × 2 métricas
    assert len(sec["H5_robustness"]) == (3 + 3 + 3) * 2 * 2
    assert all("p_holm" in r for r in sec["H5_robustness"])
    with pytest.raises(Exception):
        evaluate(run_dir, str(prep_dir), cfg, prepared)
