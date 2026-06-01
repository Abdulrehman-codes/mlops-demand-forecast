"""Tests for src/ingest.py — schema validation and demand derivation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from ingest import build_dataframe, derive_demand, validate_schema


def make_raw_payload(n: int = 48) -> dict:
    """Build a minimal Open-Meteo-style payload."""
    import pandas as pd

    times = pd.date_range("2024-01-01", periods=n, freq="h")
    return {
        "hourly": {
            "time": [t.strftime("%Y-%m-%dT%H:%M") for t in times],
            "temperature_2m": [10.0 + i * 0.1 for i in range(n)],
            "relative_humidity_2m": [60.0] * n,
            "wind_speed_10m": [8.0] * n,
            "precipitation": [0.0] * n,
            "surface_pressure": [1013.0] * n,
            "cloud_cover": [20.0] * n,
            "is_day": [1.0 if (i % 24) in range(6, 20) else 0.0 for i in range(n)],
        }
    }


def test_build_dataframe_shape():
    raw = make_raw_payload(48)
    df = build_dataframe(raw)
    assert len(df) == 48
    assert "demand_mw" in df.columns
    assert "hour" in df.columns
    assert "day_of_week" in df.columns


def test_demand_positive():
    raw = make_raw_payload(48)
    df = build_dataframe(raw)
    assert (df["demand_mw"] > 0).all()


def test_demand_minimum_clip():
    raw = make_raw_payload(24)
    df = build_dataframe(raw)
    assert (df["demand_mw"] >= 500).all()


def test_validate_schema_passes():
    raw = make_raw_payload(48)
    df = build_dataframe(raw)
    validate_schema(df)  # must not raise


def test_validate_schema_missing_column():
    raw = make_raw_payload(48)
    df = build_dataframe(raw)
    df = df.drop(columns=["demand_mw"])
    with pytest.raises(ValueError, match="Missing columns"):
        validate_schema(df)


def test_validate_schema_null_values():
    raw = make_raw_payload(48)
    df = build_dataframe(raw)
    df.loc[0, "temperature_2m"] = float("nan")
    with pytest.raises(ValueError, match="Null values"):
        validate_schema(df)


def test_validate_schema_too_few_rows():
    raw = make_raw_payload(10)
    df = build_dataframe(raw)
    # manually clear demand_mw nulls to isolate the row-count check
    df["demand_mw"] = 3000.0
    with pytest.raises(ValueError, match="Too few rows"):
        validate_schema(df)
