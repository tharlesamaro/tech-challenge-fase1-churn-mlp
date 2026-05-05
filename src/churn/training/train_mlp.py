"""Treina o MLP em PyTorch e registra no MLflow."""

from __future__ import annotations

import json
from dataclasses import asdict

import joblib
import mlflow

from churn.config import (
    METADATA_PATH,
    MLP_CHECKPOINT_PATH,
    PREPROCESSOR_PATH,
    TrainConfig,
    ensure_dirs,
    set_global_seeds,
)
from churn.data.loader import load_raw, make_splits
from churn.features.pipeline import build_preprocessor
from churn.logging_conf import get_logger
from churn.models.mlp import predict_proba, train_mlp
from churn.tracking.mlflow_utils import log_metrics, log_params, start_run
from churn.training.metrics import compute_metrics, find_best_threshold_by_cost

logger = get_logger(__name__)


def main() -> dict[str, float]:
    set_global_seeds()
    ensure_dirs()
    cfg = TrainConfig()

    df = load_raw()
    splits = make_splits(df)

    if PREPROCESSOR_PATH.exists():
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        X_train_t = preprocessor.transform(splits.X_train)
    else:
        preprocessor = build_preprocessor()
        X_train_t = preprocessor.fit_transform(splits.X_train)
        joblib.dump(preprocessor, PREPROCESSOR_PATH)

    X_val_t = preprocessor.transform(splits.X_val)
    X_test_t = preprocessor.transform(splits.X_test)

    feature_names = preprocessor.get_feature_names_out().tolist()

    with start_run(run_name="mlp-pytorch", tags={"family": "pytorch", "model": "mlp"}):
        log_params(
            {
                "model": "mlp",
                "input_dim": X_train_t.shape[1],
                "dataset_hash": splits.dataset_hash,
                **asdict(cfg.mlp),
            }
        )

        model, history = train_mlp(
            X_train_t,
            splits.y_train,
            X_val_t,
            splits.y_val,
            cfg=cfg.mlp,
            checkpoint_path=MLP_CHECKPOINT_PATH,
        )

        val_proba = predict_proba(model, X_val_t)
        test_proba = predict_proba(model, X_test_t)

        best_t, _ = find_best_threshold_by_cost(splits.y_val, val_proba)
        val_metrics = compute_metrics(splits.y_val, val_proba, threshold=best_t)
        test_metrics = compute_metrics(splits.y_test, test_proba, threshold=best_t)

        log_metrics(val_metrics, prefix="val_")
        log_metrics(test_metrics, prefix="test_")
        mlflow.log_metric("best_epoch", history.best_epoch)
        mlflow.log_metric("best_val_loss", history.best_val_loss)
        mlflow.log_metric("best_cost_threshold", best_t)

        for i, (tl, vl, va) in enumerate(
            zip(history.train_loss, history.val_loss, history.val_auc, strict=False), start=1
        ):
            mlflow.log_metric("train_loss", tl, step=i)
            mlflow.log_metric("val_loss", vl, step=i)
            mlflow.log_metric("val_auc", va, step=i)

        mlflow.log_artifact(str(MLP_CHECKPOINT_PATH))
        mlflow.log_artifact(str(PREPROCESSOR_PATH))

        metadata = {
            "feature_names": feature_names,
            "n_features": len(feature_names),
            "dataset_hash": splits.dataset_hash,
            "decision_threshold": best_t,
            "model": "mlp-pytorch",
            "hidden_dims": list(cfg.mlp.hidden_dims),
        }
        METADATA_PATH.write_text(json.dumps(metadata, indent=2))
        mlflow.log_artifact(str(METADATA_PATH))

        logger.info(
            "MLP treinado.",
            extra={
                "best_epoch": history.best_epoch,
                "val_auc": val_metrics["roc_auc"],
                "test_auc": test_metrics["roc_auc"],
                "best_threshold": best_t,
            },
        )
        return {**{f"val_{k}": v for k, v in val_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()}}


if __name__ == "__main__":
    main()
