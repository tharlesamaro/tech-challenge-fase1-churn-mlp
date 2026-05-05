"""Helpers para tracking de experimentos com MLflow."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import mlflow

from churn.config import MLFLOW_EXPERIMENT, MLFLOW_TRACKING_URI, ensure_dirs
from churn.logging_conf import get_logger

logger = get_logger(__name__)


def init_mlflow(experiment: str = MLFLOW_EXPERIMENT) -> None:
    """Configura tracking URI e cria/seleciona experimento."""
    ensure_dirs()
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(experiment)
    logger.info(
        "MLflow inicializado.",
        extra={"tracking_uri": MLFLOW_TRACKING_URI, "experiment": experiment},
    )


@contextmanager
def start_run(run_name: str, tags: dict[str, str] | None = None):
    init_mlflow()
    with mlflow.start_run(run_name=run_name) as run:
        if tags:
            mlflow.set_tags(tags)
        logger.info("MLflow run iniciado.", extra={"run_name": run_name, "run_id": run.info.run_id})
        yield run


def log_metrics(metrics: dict[str, float], prefix: str = "") -> None:
    for key, value in metrics.items():
        mlflow.log_metric(f"{prefix}{key}" if prefix else key, float(value))


def log_params(params: dict[str, Any]) -> None:
    mlflow.log_params({k: str(v) for k, v in params.items()})
