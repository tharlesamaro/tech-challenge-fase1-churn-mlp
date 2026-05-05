"""Compara a MLP com os baselines em mais de 4 métricas, incluindo custo de negócio."""

from __future__ import annotations

import json

import joblib
import mlflow
import numpy as np
import pandas as pd

from churn.config import (
    MLP_CHECKPOINT_PATH,
    MODELS_DIR,
    PREPROCESSOR_PATH,
    ensure_dirs,
    set_global_seeds,
)
from churn.data.loader import load_raw, make_splits
from churn.logging_conf import get_logger
from churn.models.mlp import load_mlp, predict_proba
from churn.tracking.mlflow_utils import start_run
from churn.training.metrics import compute_metrics, find_best_threshold_by_cost

logger = get_logger(__name__)


def main() -> pd.DataFrame:
    set_global_seeds()
    ensure_dirs()

    df = load_raw()
    splits = make_splits(df)

    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            "Preprocessor não encontrado. Rode `make baselines` antes de `make train`."
        )
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    X_val_t = preprocessor.transform(splits.X_val)
    X_test_t = preprocessor.transform(splits.X_test)

    rows: list[dict] = []

    for name in ["dummy", "logreg", "random_forest"]:
        path = MODELS_DIR / f"baseline_{name}.joblib"
        if not path.exists():
            logger.warning("Baseline ausente.", extra={"model": name, "path": str(path)})
            continue
        est = joblib.load(path)
        if hasattr(est, "predict_proba"):
            val_p = est.predict_proba(X_val_t)[:, 1]
            test_p = est.predict_proba(X_test_t)[:, 1]
        else:
            val_p = est.predict(X_val_t).astype(float)
            test_p = est.predict(X_test_t).astype(float)
        best_t, _ = find_best_threshold_by_cost(splits.y_val, val_p)
        m = compute_metrics(splits.y_test, test_p, threshold=best_t)
        rows.append({"model": name, "threshold": best_t, **m})

    if MLP_CHECKPOINT_PATH.exists():
        mlp = load_mlp(MLP_CHECKPOINT_PATH)
        val_p = predict_proba(mlp, X_val_t)
        test_p = predict_proba(mlp, X_test_t)
        best_t, _ = find_best_threshold_by_cost(splits.y_val, val_p)
        m = compute_metrics(splits.y_test, test_p, threshold=best_t)
        rows.append({"model": "mlp-pytorch", "threshold": best_t, **m})
    else:
        logger.warning("MLP ausente.", extra={"path": str(MLP_CHECKPOINT_PATH)})

    keep_cols = ["model", "threshold", "roc_auc", "pr_auc", "f1", "precision", "recall", "business_cost"]
    table = pd.DataFrame(rows)[keep_cols].sort_values("business_cost").reset_index(drop=True)

    out_path = MODELS_DIR / "comparison.csv"
    table.to_csv(out_path, index=False)

    out_md = MODELS_DIR / "comparison.md"
    # Markdown manual (sem dependência opcional `tabulate`).
    headers = "| " + " | ".join(table.columns) + " |"
    sep = "| " + " | ".join("---" for _ in table.columns) + " |"
    body = "\n".join(
        "| "
        + " | ".join(
            f"{v:.4f}" if isinstance(v, float) else str(v) for v in row
        )
        + " |"
        for row in table.itertuples(index=False, name=None)
    )
    out_md.write_text("\n".join([headers, sep, body]))

    logger.info(
        "Comparação concluída.",
        extra={"rows": len(table), "best_model": str(table.iloc[0]["model"])},
    )

    with start_run(run_name="comparison", tags={"family": "evaluation"}):
        mlflow.log_artifact(str(out_path))
        mlflow.log_artifact(str(out_md))
        for _, row in table.iterrows():
            tag = str(row["model"])
            for metric in ["roc_auc", "pr_auc", "f1", "precision", "recall", "business_cost"]:
                mlflow.log_metric(f"{tag}_{metric}", float(row[metric]))

    print_safe = json.dumps(rows, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else o)
    logger.info("Resultados detalhados.", extra={"results": print_safe})
    return table


if __name__ == "__main__":
    main()
