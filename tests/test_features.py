"""Tests for src/features.py — feature engineering and time splits."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from features import add_cyclical, engineer_features, get_feature_cols, time_split


PARAMS = {
    "features": {
        "target_col": "demand_mw",
        "drop_cols": ["time"],
        "cyclical_cols": {"hour": 24, "day_of_week": 7, "month": 12},
    },
    "data": {"val_split_days": 7, "test_split_days": 3},
}


def make_df(n_hours: int = 500) -> pd.DataFrame:
    times = pd.date_range("2024-01-01", periods=n_hours, freq="h")
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "time": times,
            "temperature_2m": rng.normal(15, 5, n_hours),
            "relative_humidity_2m": rng.uniform(40, 90, n_hours),
            "wind_speed_10m": rng.uniform(0, 30, n_hours),
            "precipitation": np.zeros(n_hours),
            "surface_pressure": rng.uniform(1005, 1020, n_hours),
            "cloud_cover": rng.uniform(0, 100, n_hours),
            "is_day": (((times.hour >= 6) & (times.hour < 20)).astype(float)),
            "hour": times.hour,
            "day_of_week": times.dayofweek,
            "month": times.month,
            "demand_mw": rng.normal(3000, 200, n_hours).clip(500),
        }
    )


def test_add_cyclical_bounds():
    df = make_df(24)
    df_out = add_cyclical(df, "hour", 24)
    assert "hour_sin" in df_out.columns
    assert "hour_cos" in df_out.columns
    assert df_out["hour_sin"].between(-1, 1).all()
    assert df_out["hour_cos"].between(-1, 1).all()


def test_add_cyclical_period_wrap():
    # sin(0) == sin(24/24 * 2pi) for hour with period=24
    df = pd.DataFrame({"hour": [0, 24]})
    df_out = add_cyclical(df, "hour", 24)
    assert abs(df_out["hour_sin"].iloc[0] - df_out["hour_sin"].iloc[1]) < 1e-9


def test_engineer_features_no_nulls():
    df = make_df(500)
    df_out = engineer_features(df, PARAMS)
    assert df_out.isnull().sum().sum() == 0


def test_engineer_features_time_dropped():
    df = make_df(500)
    df_out = engineer_features(df, PARAMS)
    assert "time" not in df_out.columns


def test_engineer_features_cyclical_cols_present():
    df = make_df(500)
    df_out = engineer_features(df, PARAMS)
    for col in ["hour_sin", "hour_cos", "day_of_week_sin", "day_of_week_cos", "month_sin", "month_cos"]:
        assert col in df_out.columns, f"Missing: {col}"


def test_time_split_sizes():
    df = make_df(1000)
    val_days, test_days = 7, 3
    train, val, test = time_split(df, val_days, test_days)
    assert len(val) == val_days * 24
    assert len(test) == test_days * 24
    assert len(train) + len(val) + len(test) == len(df)


def test_time_split_no_overlap():
    df = make_df(1000)
    df = df.reset_index(drop=True)
    train, val, test = time_split(df, 7, 3)
    train_idx = set(train.index)
    val_idx = set(val.index)
    test_idx = set(test.index)
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)


def test_time_split_too_small():
    df = make_df(10)
    with pytest.raises(ValueError, match="Not enough data"):
        time_split(df, 7, 3)


def test_get_feature_cols_excludes_target():
    df = make_df(100)
    df = engineer_features(df, PARAMS)
    feat_cols = get_feature_cols(df, "demand_mw")
    assert "demand_mw" not in feat_cols
    assert len(feat_cols) > 0
