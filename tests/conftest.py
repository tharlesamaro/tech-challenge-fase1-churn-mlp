"""Fixtures compartilhadas."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn.config import set_global_seeds
from churn.data.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES


@pytest.fixture(autouse=True)
def _seeds() -> None:
    set_global_seeds(42)


def _sample_row(churn: str = "No") -> dict:
    return {
        "customerID": "0001-AAAA",
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.5,
        "TotalCharges": 1024.0,
        "Churn": churn,
    }


@pytest.fixture
def sample_dataframe() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for i in range(200):
        row = _sample_row("Yes" if rng.random() < 0.27 else "No")
        row["customerID"] = f"{i:04d}-XXXX"
        row["tenure"] = int(rng.integers(0, 72))
        row["MonthlyCharges"] = float(rng.uniform(20, 120))
        row["TotalCharges"] = float(row["MonthlyCharges"] * max(row["tenure"], 1))
        rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture
def feature_columns() -> list[str]:
    return NUMERIC_FEATURES + CATEGORICAL_FEATURES


@pytest.fixture
def sample_payload() -> dict:
    payload = _sample_row()
    payload.pop("customerID")
    payload.pop("Churn")
    return payload
