"""Relatório estatístico a partir de `evaluation/cells.csv` (SPEC §5).

Primárias (Holm por métrica, 6 comparações): em 1% e 5%,
  P1 txgcl − gcpal (x182) · P2 txgcl − random_forest (x182) · P3 ΔH_txgcl(x110) − ΔH_txgcl(x182),
  com ΔH = métrica(txgcl) − métrica(mlp_x), mesmos atributos e seed.
"Superior": IC95 > 0, p_Holm < 0,05, ≥ 4/5 seeds positivas e nenhuma piora na outra métrica.
Secundárias, com Holm dentro de cada família e por métrica:
  H1 txgcl − cada baseline restante (mlp_x, xgboost, gcn, graphsage, gin, inspection_l_dgi), 1% e 5%;
  H3 txgcl − mascaramento aleatório (random_individual, random_groups);
  componentes (no_knn, no_edge_dropout), reverse_edges, representation;
  H4 adaptado − estático (F1 total, 35–42 e 43–49);
  H5 queda sob perturbação: Δ(txgcl) − Δ(mlp_x), H‖X vs X-only com o mesmo classificador,
     por perturbação, fração e conjunto de atributos (positivo = txgcl degrada menos).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from elab.stats import holm, paired

METRICS = ("test_f1", "test_mcc")


def _vals(df, *, family, method, features, fraction, metric, variant="base"):
    sel = df.filter((pl.col("family") == family) & (pl.col("method") == method) & (pl.col("features") == features)
                    & (pl.col("fraction") == fraction) & (pl.col("variant") == variant)).sort("seed")
    return sel["seed"].to_list(), np.array(sel[metric].to_list(), float)


def _pair(df, a: dict, b: dict, metric: str):
    sa, va = _vals(df, metric=metric, **a)
    sb, vb = _vals(df, metric=metric, **b)
    if sa != sb or not sa:
        raise ValueError(f"seeds não pareiam: {a} vs {b}")
    return va, vb


def _delta_h(df, features, fraction, metric):
    t, m = _pair(df, dict(family="main" if features == "x182" else "features", method="s003_txgcl", features=features, fraction=fraction),
                 dict(family="main" if features == "x182" else "features", method="mlp_x", features=features, fraction=fraction), metric)
    return t - m


def _family(df, comparisons, metric):
    results = []
    for name, a, b in comparisons:
        va, vb = _pair(df, a, b, metric)
        results.append({"comparison": name, "metric": metric, **paired(va, vb)})
    for r, p in zip(results, holm([r["p"] for r in results])):
        r["p_holm"] = p
    return results


def report(run_dir: Path, cfg: dict) -> str:
    df = pl.read_csv(run_dir / "evaluation" / "cells.csv")
    out: dict = {"primary": [], "secondary": {}}
    tx = lambda fam, feat, fr, variant="base": dict(family=fam, method="s003_txgcl", features=feat, fraction=fr, variant=variant)
    base = lambda method, fr: dict(family="main", method=method, features="x182", fraction=fr)

    for metric in METRICS:
        rows = []
        for fr in (0.01, 0.05):
            for name, other in (("P1 txgcl−gcpal", "gcpal"), ("P2 txgcl−random_forest", "random_forest")):
                va, vb = _pair(df, tx("main", "x182", fr), base(other, fr), metric)
                rows.append({"comparison": f"{name} @{fr:g}", "metric": metric, **paired(va, vb)})
            d110, d182 = _delta_h(df, "x110", fr, metric), _delta_h(df, "x182", fr, metric)
            rows.append({"comparison": f"P3 ΔH(x110)−ΔH(x182) @{fr:g}", "metric": metric, **paired(d110, d182)})
        for r, p in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = p
        out["primary"].extend(rows)
    by_name = {}
    for r in out["primary"]:
        by_name.setdefault(r["comparison"], {})[r["metric"]] = r
    for name, pair in by_name.items():
        for metric, r in pair.items():
            other = pair[[m for m in METRICS if m != metric][0]]
            r["superior"] = bool(r["ci95"][0] > 0 and r["p_holm"] < 0.05 and r["positive_seeds"] >= 4 and other["mean_diff"] >= 0)

    sec = out["secondary"]
    for metric in METRICS:
        sec.setdefault("H1_baselines", []).extend(_family(df, [
            (f"txgcl−{other} @{fr:g}", tx("main", "x182", fr), base(other, fr))
            for fr in (0.01, 0.05) for other in ("mlp_x", "xgboost", "gcn", "graphsage", "gin", "inspection_l_dgi")], metric))
        sec.setdefault("H3_masking", []).extend(_family(df, [
            (f"txgcl−{v}", tx("main", "x182", 0.01), tx("ablation", "x182", 0.01, v))
            for v in ("random_individual", "random_groups")], metric))
        sec.setdefault("components", []).extend(_family(df, [
            (f"txgcl−{v}", tx("main", "x182", 0.01), tx("ablation", "x182", 0.01, v))
            for v in ("no_knn", "no_edge_dropout")], metric))
        sec.setdefault("reverse_edges", []).extend(_family(df, [("reverse−txgcl", tx("reverse_edges", "x182", 0.01, "reverse_edges"), tx("main", "x182", 0.01))], metric))
        sec.setdefault("representation", []).extend(_family(df, [
            ("h_only−mlp_x", tx("representation", "x182", 0.01, "h_only"), base("mlp_x", 0.01)),
            ("txgcl−h_only", tx("main", "x182", 0.01), tx("representation", "x182", 0.01, "h_only"))], metric))
    for metric in ("test_f1", "post_f1", "pre_f1"):
        comps = []
        for method in ("s003_txgcl", "gcpal"):
            for fr in (0.01, 0.05):
                comps.append((f"{method} adapt−static @{fr:g}", dict(family="adaptation", method=method, features="x182", fraction=fr, variant="causal_adapt"),
                              dict(family="main", method=method, features="x182", fraction=fr)))
        sec.setdefault("H4_adaptation", []).extend(_family(df, comps, metric))

    rob_path = run_dir / "evaluation" / "robustness.csv"
    if rob_path.exists():
        rob = pl.read_csv(rob_path).join(df.select("cell", "family", "method", "variant", "features", "fraction", "seed"), on="cell")
        sec["H5_summary"] = (rob.group_by("method", "features", "fraction", "perturbation")
                             .agg(pl.col("delta_recall").mean().alias("delta_recall_mean"), pl.col("delta_recall").std().alias("delta_recall_sd"),
                                  pl.col("delta_f1").mean().alias("delta_f1_mean"))
                             .sort("perturbation", "fraction", "method").to_dicts())
        for metric in ("delta_recall", "delta_f1"):
            rows = []
            for (features, fraction, perturbation), _ in sorted(rob.group_by("features", "fraction", "perturbation"), key=lambda g: g[0]):
                fam = "main" if features == "x182" else "features"
                pick = lambda method: (rob.filter((pl.col("family") == fam) & (pl.col("method") == method) & (pl.col("variant") == "base")
                                                  & (pl.col("features") == features) & (pl.col("fraction") == fraction)
                                                  & (pl.col("perturbation") == perturbation)).sort("seed"))
                a, b = pick("s003_txgcl"), pick("mlp_x")
                if not a.height or a["seed"].to_list() != b["seed"].to_list():
                    continue
                rows.append({"comparison": f"txgcl−mlp_x {perturbation} {features} @{fraction:g}", "metric": metric,
                             **paired(np.array(a[metric].to_list(), float), np.array(b[metric].to_list(), float))})
            for r, p in zip(rows, holm([r["p"] for r in rows])):
                r["p_holm"] = p
            sec.setdefault("H5_robustness", []).extend(rows)

    summary = (df.group_by("family", "method", "variant", "features", "fraction")
               .agg(*[pl.col(c).mean().alias(f"{c}_mean") for c in ("test_f1", "test_mcc", "test_pr_auc", "pre_f1", "post_f1", "yield_0.01")],
                    *[pl.col(c).std().alias(f"{c}_sd") for c in ("test_f1", "test_mcc")])
               .sort("family", "fraction", "method"))
    out["summary"] = summary.to_dicts()
    (run_dir / "report.json").write_text(json.dumps(out, indent=2, default=float))
    lines = ["# Relatório S003", "", "## Comparações primárias", "", "| comparação | métrica | Δ médio | IC95 | p Holm | seeds + | superior |", "|---|---|---|---|---|---|---|"]
    for r in out["primary"]:
        lines.append(f"| {r['comparison']} | {r['metric']} | {r['mean_diff']:+.4f} | [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {r['p_holm']:.4f} | {r['positive_seeds']}/5 | {'sim' if r['superior'] else 'não'} |")
    for family, rows in out["secondary"].items():
        if not rows or "comparison" not in rows[0]:
            continue
        lines += ["", f"## Secundária: {family}", "", "| comparação | métrica | Δ médio | IC95 | p Holm | seeds + |", "|---|---|---|---|---|---|"]
        for r in rows:
            lines.append(f"| {r['comparison']} | {r['metric']} | {r['mean_diff']:+.4f} | [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {r['p_holm']:.4f} | {r['positive_seeds']}/{r['n']} |")
    lines += ["", "## Resumo por célula (média ± dp em 5 seeds)", "", "| família | método | variante | X | fração | F1 | MCC | F1 35–42 | F1 43–49 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in out["summary"]:
        lines.append(f"| {r['family']} | {r['method']} | {r['variant']} | {r['features']} | {r['fraction']:g} | {r['test_f1_mean']:.3f} ± {r['test_f1_sd'] or 0:.3f} | {r['test_mcc_mean']:.3f} ± {r['test_mcc_sd'] or 0:.3f} | {r['pre_f1_mean']:.3f} | {r['post_f1_mean']:.3f} |")
    (run_dir / "report.md").write_text("\n".join(lines) + "\n")
    return f"relatório -> {run_dir / 'report.md'}"
