"""
Feature engineering: cyclical encodings, scikit-learn ColumnTransformer pipeline.
Splits raw data into train/val/test and writes processed parquet files.

Run standalone:
    python src/features.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PARAMS_PATH = Path(__file__).parent.parent / "params.yaml"
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROC_DIR = Path(__file__).parent.parent / "data" / "processed"


def load_params() -> dict:
    with open(PARAMS_PATH) as f:
        return yaml.safe_load(f)


def add_cyclical(df: pd.DataFrame, col: str, period: int) -> pd.DataFrame:
    df = df.copy()
    df[f"{col}_sin"] = np.sin(2 * np.pi * df[col] / period)
    df[f"{col}_cos"] = np.cos(2 * np.pi * df[col] / period)
    return df


def engineer_features(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    df = df.copy()

    # Ensure calendar cols exist (may have been added by ingest already)
    if "hour" not in df.columns:
        df["hour"] = df["time"].dt.hour
    if "day_of_week" not in df.columns:
        df["day_of_week"] = df["time"].dt.dayofweek
    if "month" not in df.columns:
        df["month"] = df["time"].dt.month

    # Cyclical encodings
    for col, period in params["features"]["cyclical_cols"].items():
        df = add_cyclical(df, col, period)

    # Lag features (previous-hour values for key weather vars)
    for col in ["temperature_2m", "demand_mw"]:
        if col in df.columns:
            df[f"{col}_lag1"] = df[col].shift(1)
            df[f"{col}_lag24"] = df[col].shift(24)

    # Rolling means
    df["temp_roll6"] = df["temperature_2m"].rolling(6, min_periods=1).mean()
    df["demand_roll24"] = df["demand_mw"].rolling(24, min_periods=1).mean()

    # Drop raw calendar cols (cyclical versions kept)
    df = df.drop(columns=params["features"]["drop_cols"], errors="ignore")

    df = df.dropna().reset_index(drop=True)
    return df


def time_split(df: pd.DataFrame, val_days: int, test_days: int):
    n = len(df)
    test_n = test_days * 24
    val_n = val_days * 24
    train_n = n - val_n - test_n

    if train_n <= 0:
        raise ValueError(
            f"Not enough data for splits: {n} rows, "
            f"val={val_n}, test={test_n}"
        )

    train = df.iloc[:train_n].copy()
    val = df.iloc[train_n : train_n + val_n].copy()
    test = df.iloc[train_n + val_n :].copy()
    return train, val, test


def get_feature_cols(df: pd.DataFrame, target_col: str) -> list[str]:
    exclude = {target_col, "time", "hour", "day_of_week", "month"}
    return [c for c in df.columns if c not in exclude]


def main() -> None:
    params = load_params()
    target = params["features"]["target_col"]
    val_days = params["data"]["val_split_days"]
    test_days = params["data"]["test_split_days"]

    raw_path = RAW_DIR / "weather.parquet"
    print(f"Loading {raw_path}")
    df = pd.read_parquet(raw_path)

    df = engineer_features(df, params)
    print(f"After feature engineering: {df.shape}")

    train, val, test = time_split(df, val_days, test_days)
    print(f"Splits — train:{len(train)}  val:{len(val)}  test:{len(test)}")

    PROC_DIR.mkdir(parents=True, exist_ok=True)
    train.to_parquet(PROC_DIR / "train.parquet", index=False)
    val.to_parquet(PROC_DIR / "val.parquet", index=False)
    test.to_parquet(PROC_DIR / "test.parquet", index=False)
    print(f"Written to {PROC_DIR}")


if __name__ == "__main__":
    main()
