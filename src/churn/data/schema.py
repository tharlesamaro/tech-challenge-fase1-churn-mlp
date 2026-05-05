"""Schema do dataset Telco Churn validado com pandera."""

from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]

CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RAW_SCHEMA = DataFrameSchema(
    {
        "customerID": Column(str, nullable=False, unique=True),
        "gender": Column(str, pa.Check.isin(["Male", "Female"])),
        "SeniorCitizen": Column(int, pa.Check.isin([0, 1])),
        "Partner": Column(str, pa.Check.isin(["Yes", "No"])),
        "Dependents": Column(str, pa.Check.isin(["Yes", "No"])),
        "tenure": Column(int, pa.Check.ge(0)),
        "PhoneService": Column(str, pa.Check.isin(["Yes", "No"])),
        "MultipleLines": Column(str),
        "InternetService": Column(str),
        "OnlineSecurity": Column(str),
        "OnlineBackup": Column(str),
        "DeviceProtection": Column(str),
        "TechSupport": Column(str),
        "StreamingTV": Column(str),
        "StreamingMovies": Column(str),
        "Contract": Column(str),
        "PaperlessBilling": Column(str, pa.Check.isin(["Yes", "No"])),
        "PaymentMethod": Column(str),
        "MonthlyCharges": Column(float, pa.Check.ge(0)),
        "TotalCharges": Column(float, nullable=True, checks=pa.Check.ge(0)),
        "Churn": Column(str, pa.Check.isin(["Yes", "No"])),
    },
    strict=False,
    coerce=True,
)
