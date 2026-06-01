"""Pydantic request/response schemas for the inference API."""

from typing import Optional

from pydantic import BaseModel, Field, field_validator


class PredictRequest(BaseModel):
    temperature_2m: float = Field(..., description="Air temperature at 2m (°C)", ge=-60, le=60)
    relative_humidity_2m: float = Field(..., description="Relative humidity (%)", ge=0, le=100)
    wind_speed_10m: float = Field(..., description="Wind speed at 10m (km/h)", ge=0, le=300)
    precipitation: float = Field(..., description="Hourly precipitation (mm)", ge=0, le=500)
    surface_pressure: float = Field(..., description="Surface pressure (hPa)", ge=800, le=1100)
    cloud_cover: float = Field(..., description="Cloud cover (%)", ge=0, le=100)
    is_day: float = Field(..., description="1 if daytime, 0 if night", ge=0, le=1)
    hour: int = Field(..., description="Hour of day (0-23)", ge=0, le=23)
    day_of_week: int = Field(..., description="Day of week (0=Mon, 6=Sun)", ge=0, le=6)
    month: int = Field(..., description="Month (1-12)", ge=1, le=12)

    # Optional lag features (default to 0 if not provided)
    temperature_2m_lag1: Optional[float] = Field(None, ge=-60, le=60)
    temperature_2m_lag24: Optional[float] = Field(None, ge=-60, le=60)
    demand_mw_lag1: Optional[float] = Field(None, ge=0)
    demand_mw_lag24: Optional[float] = Field(None, ge=0)
    temp_roll6: Optional[float] = Field(None, ge=-60, le=60)
    demand_roll24: Optional[float] = Field(None, ge=0)

    model_config = {"json_schema_extra": {
        "example": {
            "temperature_2m": 18.5,
            "relative_humidity_2m": 65.0,
            "wind_speed_10m": 12.3,
            "precipitation": 0.0,
            "surface_pressure": 1013.0,
            "cloud_cover": 40.0,
            "is_day": 1.0,
            "hour": 14,
            "day_of_week": 2,
            "month": 6,
        }
    }}


class PredictResponse(BaseModel):
    demand_mw: float = Field(..., description="Predicted electricity demand (MW)")
    model_version: str = Field(..., description="Model version that served this prediction")
    model_name: str
    run_id: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str]
    model_name: str
