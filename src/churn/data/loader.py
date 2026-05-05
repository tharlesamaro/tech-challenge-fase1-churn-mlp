"""Carga, limpeza e split estratificado do Telco Churn dataset."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from churn.config import RAW_CSV, SEED, TARGET_COL
from churn.data.download import download_telco
from churn.data.schema import ALL_FEATURES, RAW_SCHEMA
from churn.logging_conf import get_logger

logger = get_logger(__name__)


@dataclass
class DataSplit:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    dataset_hash: str


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza do raw Telco: TotalCharges vem como string com espaços vazios."""
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    # ~11 linhas com TotalCharges vazio (clientes novos com tenure=0). Imputa com 0.
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["MonthlyCharges"] = df["MonthlyCharges"].astype(float)
    df["tenure"] = df["tenure"].astype(int)
    df["SeniorCitizen"] = df["SeniorCitizen"].astype(int)
    return df


def _hash_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_raw(path: Path = RAW_CSV, validate: bool = True) -> pd.DataFrame:
    """Carrega o CSV bruto, limpa e valida com pandera."""
    if not path.exists():
        download_telco(path)
    df = pd.read_csv(path)
    df = _clean(df)
    if validate:
        df = RAW_SCHEMA.validate(df, lazy=True)
    logger.info(
        "Dataset carregado.",
        extra={"rows": len(df), "cols": df.shape[1], "path": str(path)},
    )
    return df


def make_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
) -> DataSplit:
    """Split estratificado treino/val/teste."""
    y = (df[TARGET_COL] == "Yes").astype(int).to_numpy()
    X = df[ALL_FEATURES].copy()

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
    rel_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=rel_val,
        random_state=seed,
        stratify=y_trainval,
    )
    dataset_hash = _hash_file(RAW_CSV) if RAW_CSV.exists() else "n/a"
    logger.info(
        "Splits criados.",
        extra={
            "train": len(X_train),
            "val": len(X_val),
            "test": len(X_test),
            "churn_rate_train": float(y_train.mean()),
            "dataset_hash": dataset_hash,
        },
    )
    return DataSplit(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        dataset_hash=dataset_hash,
    )
