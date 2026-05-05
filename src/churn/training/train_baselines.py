"""Treina baselines sklearn (Dummy, LogReg, RandomForest) e registra no MLflow."""

from __future__ import annotations

import json

import joblib
import mlflow
import pandas as pd

from churn.config import (
    METADATA_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    TrainConfig,
    ensure_dirs,
    set_global_seeds,
)
from churn.data.loader import load_raw, make_splits
from churn.features.pipeline import build_preprocessor
from churn.logging_conf import get_logger
from churn.models.baseline import get_baselines
from churn.tracking.mlflow_utils import log_metrics, log_params, start_run
from churn.training.cv import cross_validate_baseline
from churn.training.metrics import compute_metrics, find_best_threshold_by_cost

logger = get_logger(__name__)


def main() -> dict[str, dict[str, float]]:
    set_global_seeds()
    ensure_dirs()
    cfg = TrainConfig()

    df = load_raw()
    splits = make_splits(df)

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(splits.X_train)
    X_val_t = preprocessor.transform(splits.X_val)
    X_test_t = preprocessor.transform(splits.X_test)

    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    logger.info("Preprocessor salvo.", extra={"path": str(PREPROCESSOR_PATH)})

    feature_names = preprocessor.get_feature_names_out().tolist()
    metadata = {
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "dataset_hash": splits.dataset_hash,
        "decision_threshold": cfg.decision_threshold,
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2))

    results: dict[str, dict[str, float]] = {}
    for name, estimator in get_baselines().items():
        with start_run(run_name=f"baseline-{name}", tags={"family": "sklearn", "model": name}):
            log_params(
                {
                    "model": name,
                    "decision_threshold": cfg.decision_threshold,
                    "cv_splits": cfg.cv_splits,
                    "dataset_hash": splits.dataset_hash,
                    **estimator.get_params(deep=False),
                }
            )

            estimator.fit(X_train_t, splits.y_train)
            if hasattr(estimator, "predict_proba"):
                val_proba = estimator.predict_proba(X_val_t)[:, 1]
                test_proba = estimator.predict_proba(X_test_t)[:, 1]
            else:
                val_proba = estimator.predict(X_val_t).astype(float)
                test_proba = estimator.predict(X_test_t).astype(float)

            best_t, _ = find_best_threshold_by_cost(splits.y_val, val_proba)
            val_metrics = compute_metrics(splits.y_val, val_proba, threshold=best_t)
            test_metrics = compute_metrics(splits.y_test, test_proba, threshold=best_t)

            cv_metrics = cross_validate_baseline(
                estimator,
                pd.concat([splits.X_train, splits.X_val], ignore_index=True),
                pd.concat(
                    [pd.Series(splits.y_train), pd.Series(splits.y_val)], ignore_index=True
                ).to_numpy(),
                n_splits=cfg.cv_splits,
                threshold=best_t,
            )

            log_metrics(val_metrics, prefix="val_")
            log_metrics(test_metrics, prefix="test_")
            log_metrics(cv_metrics)
            mlflow.log_metric("best_cost_threshold", best_t)

            model_path = MODELS_DIR / f"baseline_{name}.joblib"
            joblib.dump(estimator, model_path)
            mlflow.log_artifact(str(model_path))
            mlflow.log_artifact(str(PREPROCESSOR_PATH))

            logger.info(
                "Baseline treinado.",
                extra={
                    "model": name,
                    "val_auc": val_metrics["roc_auc"],
                    "test_auc": test_metrics["roc_auc"],
                    "best_threshold": best_t,
                },
            )
            results[name] = {**{f"val_{k}": v for k, v in val_metrics.items()},
                             **{f"test_{k}": v for k, v in test_metrics.items()}}

    return results


if __name__ == "__main__":
    main()
