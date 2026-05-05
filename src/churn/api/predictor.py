"""Carregamento dos artefatos e inferência."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from churn.config import METADATA_PATH, MLP_CHECKPOINT_PATH, PREPROCESSOR_PATH
from churn.logging_conf import get_logger
from churn.models.mlp import ChurnMLP, load_mlp, predict_proba

logger = get_logger(__name__)


@dataclass
class PredictorBundle:
    preprocessor: object
    model: ChurnMLP
    threshold: float
    metadata: dict
    version: str


def load_bundle(
    preprocessor_path: Path = PREPROCESSOR_PATH,
    checkpoint_path: Path = MLP_CHECKPOINT_PATH,
    metadata_path: Path = METADATA_PATH,
) -> PredictorBundle:
    if not preprocessor_path.exists() or not checkpoint_path.exists():
        raise FileNotFoundError(
            "Artefatos do modelo ausentes. Rode `make train` antes de subir a API."
        )
    preprocessor = joblib.load(preprocessor_path)
    model = load_mlp(checkpoint_path)
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    threshold = float(metadata.get("decision_threshold", 0.5))
    version = str(metadata.get("model", "mlp-pytorch")) + "@" + metadata.get("dataset_hash", "n/a")
    logger.info(
        "Predictor carregado.",
        extra={
            "version": version,
            "threshold": threshold,
            "n_features": metadata.get("n_features"),
        },
    )
    return PredictorBundle(
        preprocessor=preprocessor,
        model=model,
        threshold=threshold,
        metadata=metadata,
        version=version,
    )


def predict_one(bundle: PredictorBundle, payload: dict) -> dict:
    df = pd.DataFrame([payload])
    X = bundle.preprocessor.transform(df)
    proba = float(predict_proba(bundle.model, np.asarray(X))[0])
    klass = int(proba >= bundle.threshold)
    return {
        "churn_probability": proba,
        "churn_class": klass,
        "threshold": bundle.threshold,
        "model_version": bundle.version,
    }
