"""
Drift monitoring with Evidently.

Compares a reference window (last N days of training data) against a current
window (recent predictions log). Detects data drift and performance degradation.
Exits non-zero if drift exceeds thresholds in params.yaml so the GitHub Actions
monitor.yml workflow can conditionally dispatch a retrain.

Run:
    python src/monitor.py
"""

import json
import os
import sys
from pathlib import Path

import pandas as pd
import yaml
from evidently import ColumnMapping
from evidently.metrics import (
    ColumnDriftMetric,
    DatasetDriftMetric,
    DatasetMissingValuesSummaryMetric,
    RegressionQualityMetric,
)
from evidently.report import Report

PARAMS_PATH = Path(__file__).parent.parent / "params.yaml"
PROC_DIR = Path(__file__).parent.parent / "data" / "processed"
REPORTS_DIR = Path(__file__).parent.parent / "reports" / "drift"
LOG_FILE = Path(os.getenv("LOG_FILE", "logs/predictions.jsonl"))
DRIFT_RESULT_FILE = Path(__file__).parent.parent / "reports" / "drift_result.json"

FEATURE_COLS = [
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "precipitation",
    "surface_pressure",
    "cloud_cover",
    "is_day",
]


def load_params() -> dict:
    with open(PARAMS_PATH) as f:
        return yaml.safe_load(f)


def load_reference(params: dict) -> pd.DataFrame:
    """Last `reference_window_days` × 24 rows from the training set."""
    ref_days = params["monitor"]["reference_window_days"]
    train_df = pd.read_parquet(PROC_DIR / "train.parquet")
    n = ref_days * 24
    return train_df.tail(n).reset_index(drop=True)


def load_current_from_log(params: dict) -> pd.DataFrame | None:
    """Read recent prediction inputs from the JSONL prediction log."""
    current_days = params["monitor"]["current_window_days"]

    if not LOG_FILE.exists():
        return None

    records = []
    with open(LOG_FILE) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                    row = r.get("input", {})
                    row["demand_mw"] = r.get("prediction")
                    records.append(row)
                except json.JSONDecodeError:
                    continue

    if not records:
        return None

    df = pd.DataFrame(records)
    n = current_days * 24
    return df.tail(n).reset_index(drop=True)


def load_current_from_data(params: dict) -> pd.DataFrame:
    """Fallback: use test/val split as synthetic current window."""
    test_df = pd.read_parquet(PROC_DIR / "test.parquet")
    current_days = params["monitor"]["current_window_days"]
    n = current_days * 24
    return test_df.tail(n).reset_index(drop=True)


def run_drift_report(reference: pd.DataFrame, current: pd.DataFrame, target: str) -> dict:
    available_features = [c for c in FEATURE_COLS if c in reference.columns and c in current.columns]

    column_mapping = ColumnMapping(
        target=target,
        prediction=None,
        numerical_features=available_features,
    )

    metrics = [DatasetDriftMetric(), DatasetMissingValuesSummaryMetric()]
    for col in available_features[:5]:  # limit to top 5 for speed
        metrics.append(ColumnDriftMetric(column_name=col))

    if target in reference.columns and target in current.columns:
        metrics.append(RegressionQualityMetric())

    report = Report(metrics=metrics)
    report.run(
        reference_data=reference[available_features + ([target] if target in reference.columns else [])],
        current_data=current[available_features + ([target] if target in current.columns else [])],
        column_mapping=column_mapping,
    )

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "drift_report.html"
    report.save_html(str(report_path))
    print(f"Drift report saved → {report_path}")

    result_dict = report.as_dict()
    return result_dict


def extract_drift_decision(report_dict: dict, params: dict) -> tuple[bool, dict]:
    threshold = params["monitor"]["drift_threshold"]
    perf_threshold = params["monitor"]["performance_degradation"]

    summary = {}
    drift_detected = False

    for metric_result in report_dict.get("metrics", []):
        metric_id = metric_result.get("metric", "")
        result = metric_result.get("result", {})

        if "DatasetDriftMetric" in metric_id:
            drift_share = result.get("drift_share", 0.0)
            dataset_drift = result.get("dataset_drift", False)
            summary["drift_share"] = drift_share
            summary["dataset_drift"] = dataset_drift
            if dataset_drift or drift_share >= threshold:
                drift_detected = True
                print(f"Data drift detected: share={drift_share:.3f} (threshold={threshold})")

        if "RegressionQualityMetric" in metric_id:
            current_rmse = result.get("current", {}).get("rmse", None)
            ref_rmse = result.get("reference", {}).get("rmse", None)
            summary["current_rmse"] = current_rmse
            summary["reference_rmse"] = ref_rmse
            if current_rmse and ref_rmse and ref_rmse > 0:
                perf_degradation = (current_rmse - ref_rmse) / ref_rmse
                summary["performance_degradation"] = perf_degradation
                if perf_degradation >= perf_threshold:
                    drift_detected = True
                    print(
                        f"Performance degradation detected: {perf_degradation:.3f} (threshold={perf_threshold})"
                    )

    return drift_detected, summary


def main() -> None:
    params = load_params()
    target = params["features"]["target_col"]

    reference = load_reference(params)
    print(f"Reference window: {len(reference)} rows")

    current = load_current_from_log(params)
    if current is None or len(current) < 24:
        print("No/insufficient prediction log — using test split as synthetic current window")
        current = load_current_from_data(params)
    print(f"Current window: {len(current)} rows")

    report_dict = run_drift_report(reference, current, target)
    drift_detected, summary = extract_drift_decision(report_dict, params)

    # Write result for GitHub Actions + dashboard
    result = {
        "drift_detected": drift_detected,
        "summary": summary,
    }
    DRIFT_RESULT_FILE.parent.mkdir(exist_ok=True)
    with open(DRIFT_RESULT_FILE, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Drift result → {DRIFT_RESULT_FILE}")

    if drift_detected:
        print("DRIFT DETECTED — triggering retrain")
        sys.exit(2)  # exit 2 = drift; GitHub Actions can check this
    else:
        print("No drift detected — pipeline stable")
        sys.exit(0)


if __name__ == "__main__":
    main()
