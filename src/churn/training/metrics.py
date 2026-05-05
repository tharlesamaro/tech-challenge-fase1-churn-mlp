"""Métricas técnicas e de negócio (custo de churn evitado)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from churn.config import COST_FN, COST_FP


def compute_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Métricas obrigatórias: AUC-ROC, PR-AUC, F1, Precision, Recall + custo."""
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    business_cost = float(fn * COST_FN + fp * COST_FP)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "business_cost": business_cost,
        "threshold": float(threshold),
    }


def find_best_threshold_by_cost(
    y_true: np.ndarray, y_proba: np.ndarray, grid: np.ndarray | None = None
) -> tuple[float, float]:
    """Threshold que minimiza custo de negócio (FN*COST_FN + FP*COST_FP)."""
    if grid is None:
        grid = np.linspace(0.05, 0.95, 19)
    best_t, best_cost = 0.5, float("inf")
    for t in grid:
        y_pred = (y_proba >= t).astype(int)
        _tn, fp, fn, _tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        cost = fn * COST_FN + fp * COST_FP
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    return best_t, best_cost
