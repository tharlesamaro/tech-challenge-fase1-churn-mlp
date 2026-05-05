"""Configurações centrais: paths, seeds, hiperparâmetros."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
MLRUNS_DIR = ROOT_DIR / "mlruns"

RAW_CSV = RAW_DIR / "telco_churn.csv"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessor.joblib"
MLP_CHECKPOINT_PATH = MODELS_DIR / "mlp.pt"
METADATA_PATH = MODELS_DIR / "metadata.json"

SEED = 42
TARGET_COL = "Churn"
ID_COL = "customerID"

MLFLOW_EXPERIMENT = "churn-prediction"
MLFLOW_TRACKING_URI = f"file://{MLRUNS_DIR}"

# Custo de negócio: peso de errar ao prever churn.
# FN (perder cliente sem ação) custa muito mais que FP (oferecer retenção a quem ficaria).
COST_FN = 100.0  # cliente perdido
COST_FP = 10.0  # custo de campanha de retenção desnecessária


@dataclass(frozen=True)
class MLPConfig:
    hidden_dims: tuple[int, ...] = (128, 64, 32)
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    max_epochs: int = 200
    early_stopping_patience: int = 15
    val_size: float = 0.15
    test_size: float = 0.15


@dataclass(frozen=True)
class TrainConfig:
    cv_splits: int = 5
    decision_threshold: float = 0.5
    mlp: MLPConfig = field(default_factory=MLPConfig)


def set_global_seeds(seed: int = SEED) -> None:
    """Fixa seeds para reprodutibilidade."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def ensure_dirs() -> None:
    for p in (DATA_DIR, RAW_DIR, PROCESSED_DIR, MODELS_DIR, MLRUNS_DIR):
        p.mkdir(parents=True, exist_ok=True)
