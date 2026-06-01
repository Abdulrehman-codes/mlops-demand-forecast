"""
Pull fresh hourly weather data from Open-Meteo and derive an electricity-demand
proxy target. Validates schema, writes data/raw/weather.parquet, then dvc-adds it.

Run:
    python src/ingest.py
"""

import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

PARAMS_PATH = Path(__file__).parent.parent / "params.yaml"
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

HOURLY_VARIABLES = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "is_day",
]

REQUIRED_SCHEMA = {
    "time": "datetime64[ns]",
    "temperature_2m": float,
    "relative_humidity_2m": float,
    "wind_speed_10m": float,
    "precipitation": float,
    "surface_pressure": float,
    "cloud_cover": float,
    "is_day": float,
    "demand_mw": float,
}


def load_params() -> dict:
    with open(PARAMS_PATH) as f:
        return yaml.safe_load(f)


def fetch_weather(lat: float, lon: float, start: str, end: str, timezone: str) -> dict:
    params = {
        "latitude": lat,
        "longitude": lon,
        "hourly": ",".join(HOURLY_VARIABLES),
        "start_date": start,
        "end_date": end,
        "timezone": timezone,
    }
    resp = requests.get(OPEN_METEO_URL, params=params, timeout=60)
    resp.raise_for_status()
    return resp.json()


def derive_demand(df: pd.DataFrame) -> pd.Series:
    """
    Synthetic but realistic electricity-demand proxy in MW.
    Formula: base + temp_effect (heating/cooling) + time_of_day + weekday + noise
    """
    rng = np.random.default_rng(42)
    base = 3_000.0

    # Heating (T < 15°C) and cooling (T > 22°C) loads
    temp = df["temperature_2m"].values
    temp_effect = np.where(temp < 15, (15 - temp) * 80, 0) + np.where(
        temp > 22, (temp - 22) * 60, 0
    )

    # Morning ramp-up (7–9 h), evening peak (18–21 h)
    hour = df["hour"].values
    tod = (
        np.where((hour >= 7) & (hour <= 9), 400, 0)
        + np.where((hour >= 18) & (hour <= 21), 600, 0)
        + np.where((hour >= 0) & (hour <= 5), -500, 0)
    )

    # Weekday vs. weekend
    is_weekday = (df["day_of_week"] < 5).astype(float).values
    weekday_lift = is_weekday * 300

    # Humidity discomfort bonus
    hum = df["relative_humidity_2m"].values
    hum_effect = np.where(hum > 70, (hum - 70) * 5, 0)

    noise = rng.normal(0, 50, len(df))

    return pd.Series(
        base + temp_effect + tod + weekday_lift + hum_effect + noise,
        index=df.index,
        name="demand_mw",
    ).clip(lower=500)


def build_dataframe(raw: dict) -> pd.DataFrame:
    hourly = raw["hourly"]
    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)

    # Calendar features used in demand derivation
    df["hour"] = df["time"].dt.hour
    df["day_of_week"] = df["time"].dt.dayofweek
    df["month"] = df["time"].dt.month

    df["demand_mw"] = derive_demand(df)
    return df


def validate_schema(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_SCHEMA if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns after ingestion: {missing}")

    null_counts = df[list(REQUIRED_SCHEMA.keys())].isnull().sum()
    bad = null_counts[null_counts > 0]
    if not bad.empty:
        raise ValueError(f"Null values found:\n{bad}")

    if len(df) < 24:
        raise ValueError(f"Too few rows: {len(df)} — expected at least 24 hours")


def dvc_add_and_push(path: Path) -> None:
    rel = str(path.relative_to(Path.cwd()))
    print(f"Running: dvc add {rel}")
    subprocess.run(["dvc", "add", rel], check=True)
    print("Running: dvc push")
    result = subprocess.run(["dvc", "push"], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"dvc push warning (may need remote configured): {result.stderr}")
    else:
        print("dvc push OK")


def main() -> None:
    params = load_params()
    lat_str, lon_str = params["data"]["location"].split(",")
    lat, lon = float(lat_str), float(lon_str)
    timezone = params["data"]["timezone"]
    lookback = params["data"]["lookback_days"]

    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=lookback)

    print(f"Fetching Open-Meteo data {start_date} → {end_date} for ({lat}, {lon})")
    raw = fetch_weather(lat, lon, str(start_date), str(end_date), timezone)

    df = build_dataframe(raw)
    print(f"Built dataframe: {df.shape[0]} rows × {df.shape[1]} cols")

    validate_schema(df)
    print("Schema validation passed")

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RAW_DIR / "weather.parquet"
    df.to_parquet(out_path, index=False)
    print(f"Saved → {out_path}")

    # Only dvc-add when running inside the real pipeline (not local dev without dvc)
    if os.getenv("DVC_ROOT") or Path(".dvc").exists():
        dvc_add_and_push(out_path)
    else:
        print("DVC not initialised — skipping dvc add (run 'dvc init' first)")


if __name__ == "__main__":
    main()
