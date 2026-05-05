"""Testes de schema (pandera)."""

from __future__ import annotations

import pandas as pd
import pandera.errors as pa_errors
import pytest

from churn.data.schema import RAW_SCHEMA


def test_schema_accepts_valid_dataframe(sample_dataframe: pd.DataFrame) -> None:
    validated = RAW_SCHEMA.validate(sample_dataframe, lazy=True)
    assert len(validated) == len(sample_dataframe)


def test_schema_rejects_invalid_gender(sample_dataframe: pd.DataFrame) -> None:
    bad = sample_dataframe.copy()
    bad.loc[0, "gender"] = "Other"
    with pytest.raises(pa_errors.SchemaErrors):
        RAW_SCHEMA.validate(bad, lazy=True)


def test_schema_rejects_negative_tenure(sample_dataframe: pd.DataFrame) -> None:
    bad = sample_dataframe.copy()
    bad.loc[0, "tenure"] = -1
    with pytest.raises(pa_errors.SchemaErrors):
        RAW_SCHEMA.validate(bad, lazy=True)
