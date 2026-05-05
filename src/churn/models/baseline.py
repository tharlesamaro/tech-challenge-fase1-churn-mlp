"""Modelos baseline em sklearn (Dummy, Logistic Regression, Random Forest)."""

from __future__ import annotations

from typing import Any

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from churn.config import SEED


def get_baselines() -> dict[str, Any]:
    """Catálogo de baselines a treinar."""
    return {
        "dummy": DummyClassifier(strategy="prior", random_state=SEED),
        "logreg": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED,
            solver="lbfgs",
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        ),
    }
