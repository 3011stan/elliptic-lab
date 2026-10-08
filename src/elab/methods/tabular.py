"""Métodos só com X: mlp_x, random_forest, xgboost (port do hgcl-elliptic).

RF e XGB usam pesos de classe calculados só no subconjunto de ajuste. Seleção por (F1, MCC) na
validação com threshold da grade; refit em ajuste ∪ validação.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from elab.data.prepare import Snapshot
from elab.methods.base import Ctx, Fitted, Task, to_numpy
from elab.methods.downstream import fit_mlp, mlp_scores, select_threshold


def _x(snapshots: list[Snapshot]) -> torch.Tensor:
    return torch.cat([s.x for s in snapshots])


def class_weights(labels: np.ndarray) -> dict[int, float]:
    counts = {c: int((labels == c).sum()) for c in (0, 1)}
    return {c: len(labels) / (2 * n) for c, n in counts.items()}


class MLPX:
    name = "mlp_x"

    def pretrain_spec(self, cfg):
        return None

    def fit(self, task: Task, h_dev, ctx: Ctx) -> Fitted:
        return fit_mlp(_x(task.dev), task.labels, ctx)

    def predict(self, fitted, snapshots, h, ctx) -> np.ndarray:
        return mlp_scores(fitted, _x(snapshots))


class _SklearnLike:
    """Base para modelos de árvore: busca em grade na validação e refit."""
    name = ""

    def pretrain_spec(self, cfg):
        return None

    def _candidates(self, ctx, labels_fit):  # pragma: no cover - sobrescrito
        raise NotImplementedError

    def fit(self, task: Task, h_dev, ctx: Ctx) -> Fitted:
        x = to_numpy(_x(task.dev))
        y = to_numpy(task.labels).astype(np.int64)
        fit, val, refit = (to_numpy(i).astype(np.int64) for i in (ctx.fit, ctx.val, ctx.refit))
        best = None
        for params, build in self._candidates(ctx, y[fit]):
            model = build()
            model.fit(x[fit], y[fit])
            threshold, f1, mcc = select_threshold(model.predict_proba(x[val])[:, 1], y[val], ctx.req("threshold_grid"))
            key = (f1, mcc, *[-v for v in params.values()])
            if best is None or key > best[0]:
                best = (key, threshold, params, build)
        key, threshold, params, build = best
        model = build()
        model.fit(x[refit], y[refit])
        return Fitted(model, threshold, key[0], key[1], params)

    def predict(self, fitted, snapshots, h, ctx) -> np.ndarray:
        return fitted.model.predict_proba(to_numpy(_x(snapshots)))[:, 1]


class RandomForest(_SklearnLike):
    name = "random_forest"

    def _candidates(self, ctx, labels_fit):
        weights = class_weights(labels_fit)
        for leaf in ctx.req("rf_min_samples_leaf"):
            yield {"min_samples_leaf": leaf}, (lambda leaf=leaf: RandomForestClassifier(
                n_estimators=ctx.req("rf_estimators"), min_samples_leaf=leaf, class_weight=weights,
                random_state=ctx.seed, n_jobs=ctx.req("cpu_jobs")))


class XGBoost(_SklearnLike):
    name = "xgboost"

    def _candidates(self, ctx, labels_fit):
        scale = float((labels_fit == 0).sum() / max(1, (labels_fit == 1).sum()))
        device = "cuda" if ctx.device.type == "cuda" else "cpu"
        for depth in ctx.req("xgb_max_depth"):
            for lr in ctx.req("xgb_lr"):
                yield {"max_depth": depth, "learning_rate": lr}, (lambda depth=depth, lr=lr: XGBClassifier(
                    n_estimators=ctx.req("xgb_estimators"), max_depth=depth, learning_rate=lr, scale_pos_weight=scale,
                    objective="binary:logistic", eval_metric="logloss", tree_method="hist", device=device,
                    random_state=ctx.seed, n_jobs=ctx.req("cpu_jobs")))
