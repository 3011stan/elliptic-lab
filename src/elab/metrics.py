"""Métricas de teste sobre nós rotulados (0/1) dos passos 35–49.

- pooled: F1 e MCC da classe ilícita, Precision, Recall, PR-AUC.
- por snapshot e por janela (antes do choque 35–42, depois 43–49).
- yield@k: em cada snapshot, fração de ilícitas entre os k% de maior score (só nós rotulados),
  média sobre os snapshots.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, matthews_corrcoef, precision_score, recall_score


def binary(y: np.ndarray, scores: np.ndarray, threshold) -> dict:
    pred = (scores >= threshold).astype(np.int64)
    has_both = len(np.unique(y)) == 2
    return {
        "f1": float(f1_score(y, pred, pos_label=1, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if has_both else float("nan"),
        "precision": float(precision_score(y, pred, pos_label=1, zero_division=0)),
        "recall": float(recall_score(y, pred, pos_label=1, zero_division=0)),
        "pr_auc": float(average_precision_score(y, scores)) if y.sum() > 0 else float("nan"),
        "support_illicit": int(y.sum()), "support": int(len(y)),
    }


def yield_at(y: np.ndarray, scores: np.ndarray, k: float) -> float:
    n = max(1, math.ceil(k * len(y)))
    top = np.argsort(-scores, kind="stable")[:n]
    return float(y[top].mean())
