"""Smoke test ponta a ponta com sample dataset (sem download externo)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from churn.config import MLPConfig
from churn.features.pipeline import build_preprocessor
from churn.models.mlp import predict_proba, train_mlp
from churn.training.metrics import compute_metrics


def test_end_to_end_pipeline_with_logreg(sample_dataframe: pd.DataFrame, feature_columns: list[str]) -> None:
    y = (sample_dataframe["Churn"] == "Yes").astype(int).to_numpy()
    X = sample_dataframe[feature_columns]
    pre = build_preprocessor()
    Xt = pre.fit_transform(X)

    clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=42)
    clf.fit(Xt, y)
    proba = clf.predict_proba(Xt)[:, 1]

    metrics = compute_metrics(y, proba)
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert "business_cost" in metrics


def test_end_to_end_pipeline_with_mlp(sample_dataframe: pd.DataFrame, feature_columns: list[str]) -> None:
    y = (sample_dataframe["Churn"] == "Yes").astype(int).to_numpy()
    X = sample_dataframe[feature_columns]
    pre = build_preprocessor()
    Xt = pre.fit_transform(X).astype(np.float32)
    cfg = MLPConfig(hidden_dims=(16, 8), max_epochs=8, early_stopping_patience=3, batch_size=32)
    model, history = train_mlp(Xt, y, Xt, y, cfg=cfg)
    proba = predict_proba(model, Xt)
    assert proba.shape == y.shape
    assert history.best_epoch >= 1
