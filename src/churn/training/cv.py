"""Validação cruzada estratificada para baselines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from churn.config import SEED
from churn.features.pipeline import build_preprocessor
from churn.training.metrics import compute_metrics


def cross_validate_baseline(
    estimator,
    X: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = 5,
    threshold: float = 0.5,
    seed: int = SEED,
) -> dict[str, float]:
    """Roda StratifiedKFold com pipeline (preproc + estimator) e devolve média das métricas."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_metrics = []
    for _fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y[tr_idx], y[va_idx]
        preprocessor = build_preprocessor()
        X_tr_t = preprocessor.fit_transform(X_tr)
        X_va_t = preprocessor.transform(X_va)
        model = clone(estimator)
        model.fit(X_tr_t, y_tr)
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X_va_t)[:, 1]
        else:
            proba = model.predict(X_va_t).astype(float)
        fold_metrics.append(compute_metrics(y_va, proba, threshold=threshold))

    keys = ["roc_auc", "pr_auc", "f1", "precision", "recall", "business_cost"]
    return {f"cv_{k}_mean": float(np.mean([m[k] for m in fold_metrics])) for k in keys}
