"""
Streamlit dashboard — MLOps system overview.

Sections:
  1. Current Production model + key metrics
  2. Experiment history (all MLflow runs)
  3. Latest drift report summary
  4. Live prediction tester

Run:
    streamlit run dashboard/app.py

Environment variables (same as the rest of the system):
    DAGSHUB_USERNAME, DAGSHUB_REPO_NAME, DAGSHUB_USER_TOKEN
    API_BASE_URL — base URL of the deployed FastAPI service
"""

import json
import os
from pathlib import Path

import mlflow
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from mlflow.tracking import MlflowClient

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
MODEL_NAME = "demand-forecast"


# ── MLflow setup ────────────────────────────────────────────────────────────

@st.cache_resource
def get_mlflow_client():
    dagshub_user = os.environ.get("DAGSHUB_USERNAME", "")
    dagshub_repo = os.environ.get("DAGSHUB_REPO_NAME", "")
    dagshub_token = os.environ.get("DAGSHUB_USER_TOKEN", "")

    if dagshub_user and dagshub_repo:
        tracking_uri = f"https://dagshub.com/{dagshub_user}/{dagshub_repo}.mlflow"
        mlflow.set_tracking_uri(tracking_uri)
        os.environ["MLFLOW_TRACKING_USERNAME"] = dagshub_user
        os.environ["MLFLOW_TRACKING_PASSWORD"] = dagshub_token
    else:
        mlflow.set_tracking_uri("mlruns")

    return MlflowClient()


# ── Data loaders (cached with short TTL) ────────────────────────────────────

@st.cache_data(ttl=120)
def get_production_version():
    client = get_mlflow_client()
    try:
        versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
        return versions[0] if versions else None
    except Exception:
        return None


@st.cache_data(ttl=120)
def get_all_runs():
    client = get_mlflow_client()
    try:
        exp = client.get_experiment_by_name("demand-forecasting")
        if exp is None:
            return pd.DataFrame()
        runs = client.search_runs(
            experiment_ids=[exp.experiment_id],
            order_by=["start_time DESC"],
            max_results=50,
        )
        if not runs:
            return pd.DataFrame()
        records = []
        for r in runs:
            records.append(
                {
                    "run_id": r.info.run_id[:8],
                    "start_time": pd.to_datetime(r.info.start_time, unit="ms"),
                    "status": r.info.status,
                    "val_rmse": r.data.metrics.get("val_rmse"),
                    "val_mae": r.data.metrics.get("val_mae"),
                    "val_r2": r.data.metrics.get("val_r2"),
                    "n_estimators": r.data.params.get("n_estimators"),
                    "learning_rate": r.data.params.get("learning_rate"),
                }
            )
        return pd.DataFrame(records)
    except Exception as e:
        st.warning(f"Could not load runs: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=300)
def get_drift_result():
    drift_file = Path("reports/drift_result.json")
    if drift_file.exists():
        with open(drift_file) as f:
            return json.load(f)
    return None


@st.cache_data(ttl=300)
def get_metrics_report():
    metrics_file = Path("reports/metrics.json")
    if metrics_file.exists():
        with open(metrics_file) as f:
            return json.load(f)
    return None


# ── Page layout ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Demand Forecast MLOps Dashboard",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Demand Forecast — MLOps Dashboard")
st.caption("Auto-retraining pipeline on free infra · DagsHub + MLflow + GitHub Actions + Render")

# ─────────────────────────────────────────────────────────────────────────────
# Section 1 — Production model status
# ─────────────────────────────────────────────────────────────────────────────
st.header("1. Production Model")

prod = get_production_version()
metrics_report = get_metrics_report()

col1, col2, col3, col4 = st.columns(4)

if prod:
    col1.metric("Model version", f"v{prod.version}")
    col2.metric("Run ID", prod.run_id[:8])
    col3.metric("Stage", prod.current_stage)
else:
    col1.metric("Model version", "—")
    col2.metric("Run ID", "—")
    col3.metric("Stage", "No Production model yet")

if metrics_report:
    candidate_rmse = metrics_report.get("candidate_rmse")
    prod_rmse = metrics_report.get("production_rmse")
    decision = metrics_report.get("decision", "—")

    col4.metric(
        "Last eval decision",
        decision.replace("_", " ").title(),
        delta=f"RMSE {candidate_rmse}" if candidate_rmse else None,
    )

    col_a, col_b = st.columns(2)
    if candidate_rmse:
        col_a.metric("Candidate RMSE (test)", f"{candidate_rmse:.2f} MW")
    if prod_rmse:
        col_b.metric("Production RMSE (test)", f"{prod_rmse:.2f} MW")
else:
    col4.metric("Last eval", "No report yet")

# ─────────────────────────────────────────────────────────────────────────────
# Section 2 — Experiment history
# ─────────────────────────────────────────────────────────────────────────────
st.header("2. Experiment History")

runs_df = get_all_runs()

if runs_df.empty:
    st.info("No MLflow runs found. Run the pipeline first.")
else:
    st.dataframe(
        runs_df.style.format(
            {
                "val_rmse": "{:.2f}",
                "val_mae": "{:.2f}",
                "val_r2": "{:.4f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
    )

    fig = px.line(
        runs_df.dropna(subset=["val_rmse"]).sort_values("start_time"),
        x="start_time",
        y="val_rmse",
        markers=True,
        title="Validation RMSE over time",
        labels={"val_rmse": "RMSE (MW)", "start_time": "Run time"},
    )
    st.plotly_chart(fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# Section 3 — Drift report
# ─────────────────────────────────────────────────────────────────────────────
st.header("3. Latest Drift Report")

drift = get_drift_result()

if drift is None:
    st.info("No drift report found. Run `python src/monitor.py` or wait for the scheduled check.")
else:
    detected = drift.get("drift_detected", False)
    summary = drift.get("summary", {})

    status_color = "red" if detected else "green"
    status_label = "DRIFT DETECTED" if detected else "No Drift"
    st.markdown(
        f"**Status:** :{status_color}[{status_label}]"
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Drift share", f"{summary.get('drift_share', 0):.1%}" if "drift_share" in summary else "—")
    c2.metric("Current RMSE", f"{summary.get('current_rmse', '—'):.2f} MW" if isinstance(summary.get('current_rmse'), float) else "—")
    c3.metric("Reference RMSE", f"{summary.get('reference_rmse', '—'):.2f} MW" if isinstance(summary.get('reference_rmse'), float) else "—")

    if "performance_degradation" in summary:
        st.metric(
            "Performance degradation",
            f"{summary['performance_degradation']:.1%}",
            delta_color="inverse",
        )

    # Embed HTML drift report if present
    drift_html = Path("reports/drift/drift_report.html")
    if drift_html.exists():
        with st.expander("Full Evidently Drift Report"):
            st.components.v1.html(drift_html.read_text(), height=600, scrolling=True)

# ─────────────────────────────────────────────────────────────────────────────
# Section 4 — Live prediction tester
# ─────────────────────────────────────────────────────────────────────────────
st.header("4. Live Prediction Tester")

with st.form("predict_form"):
    col_a, col_b, col_c = st.columns(3)

    temp = col_a.number_input("Temperature (°C)", value=18.5, min_value=-30.0, max_value=50.0)
    humidity = col_b.number_input("Humidity (%)", value=65.0, min_value=0.0, max_value=100.0)
    wind = col_c.number_input("Wind speed (km/h)", value=12.0, min_value=0.0, max_value=200.0)

    col_d, col_e, col_f = st.columns(3)
    precip = col_d.number_input("Precipitation (mm)", value=0.0, min_value=0.0, max_value=200.0)
    pressure = col_e.number_input("Surface pressure (hPa)", value=1013.0, min_value=900.0, max_value=1100.0)
    cloud = col_f.number_input("Cloud cover (%)", value=40.0, min_value=0.0, max_value=100.0)

    col_g, col_h, col_i = st.columns(3)
    is_day = col_g.selectbox("Is daytime?", [1, 0], format_func=lambda x: "Yes" if x else "No")
    hour = col_h.slider("Hour of day", 0, 23, 14)
    dow = col_i.selectbox("Day of week", list(range(7)), format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x])
    month = st.slider("Month", 1, 12, 6)

    submitted = st.form_submit_button("Predict demand")

if submitted:
    payload = {
        "temperature_2m": temp,
        "relative_humidity_2m": humidity,
        "wind_speed_10m": wind,
        "precipitation": precip,
        "surface_pressure": pressure,
        "cloud_cover": cloud,
        "is_day": float(is_day),
        "hour": hour,
        "day_of_week": dow,
        "month": month,
    }
    try:
        resp = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        result = resp.json()
        st.success(f"Predicted demand: **{result['demand_mw']:.0f} MW**")
        st.caption(f"Served by model v{result['model_version']} · run {result['run_id'][:8]}")
    except requests.exceptions.ConnectionError:
        st.error(f"Cannot connect to API at {API_BASE_URL}. Is the inference service running?")
    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption(
    "Source: [GitHub](https://github.com) · "
    "Tracking: [DagsHub MLflow](https://dagshub.com) · "
    "API: [Render](https://render.com)"
)
