"""
Evaluate the candidate model against the current Production model on the
holdout test set. Promote the candidate to "Production" if it beats the
threshold defined in params.yaml; otherwise keep the existing Production model.

Run:
    python src/evaluate.py
"""

import json
import os
import sys
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient

PARAMS_PATH = Path(__file__).parent.parent / "params.yaml"
PROC_DIR = Path(__file__).parent.parent / "data" / "processed"
MODEL_DIR = Path(__file__).parent.parent / "models" / "candidate"
REPORTS_DIR = Path(__file__).parent.parent / "reports"
MODEL_NAME = "demand-forecast"


def load_params() -> dict:
    with open(PARAMS_PATH) as f:
        return yaml.safe_load(f)


def setup_mlflow() -> None:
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


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def get_production_model(client: MlflowClient):
    """Return the Production-stage model version object, or None."""
    try:
        versions = client.get_latest_versions(MODEL_NAME, stages=["Production"])
        return versions[0] if versions else None
    except Exception:
        return None


def load_production_model(client: MlflowClient, prod_version):
    """Download and load the Production model artifact."""
    model_uri = f"models:/{MODEL_NAME}/Production"
    model = mlflow.lightgbm.load_model(model_uri)
    return model


def promote_to_production(client: MlflowClient, run_id: str, candidate_version: str) -> None:
    """Transition the given version to Production, archive the previous one."""
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=candidate_version,
        stage="Production",
        archive_existing_versions=True,
    )
    client.set_model_version_tag(MODEL_NAME, candidate_version, "promoted_from_run", run_id)
    print(f"Promoted version {candidate_version} to Production")


def reject_candidate(client: MlflowClient, candidate_version: str) -> None:
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=candidate_version,
        stage="Archived",
    )
    print(f"Rejected candidate version {candidate_version} — archived")


def get_latest_candidate_version(client: MlflowClient, run_id: str) -> str:
    """Find the registry version created from this run."""
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    for v in sorted(versions, key=lambda x: int(x.version), reverse=True):
        if v.run_id == run_id:
            return v.version
    # Fallback: return newest version
    if versions:
        return max(versions, key=lambda x: int(x.version)).version
    raise RuntimeError(f"No versions found for model {MODEL_NAME}")


def main() -> None:
    params = load_params()
    target = params["features"]["target_col"]
    eval_cfg = params["evaluate"]
    threshold = eval_cfg["improvement_threshold"]
    fallback = eval_cfg["fallback_to_first"]

    setup_mlflow()
    client = MlflowClient()

    # Load test set
    test_df = pd.read_parquet(PROC_DIR / "test.parquet")

    # Load candidate from local artifact
    candidate_bundle = joblib.load(MODEL_DIR / "model.pkl")
    candidate_model = candidate_bundle["model"]
    meta = candidate_bundle["meta"]
    feature_cols = meta["feature_cols"]
    run_id = meta["run_id"]

    X_test = test_df[feature_cols].values
    y_test = test_df[target].values

    candidate_preds = candidate_model.predict(X_test)
    candidate_rmse = rmse(y_test, candidate_preds)
    print(f"Candidate RMSE on test set: {candidate_rmse:.4f}")

    # Get current Production model
    prod_version = get_production_model(client)

    decision = "unknown"

    if prod_version is None:
        if fallback:
            print("No Production model exists — promoting candidate as first production model")
            candidate_version = get_latest_candidate_version(client, run_id)
            promote_to_production(client, run_id, candidate_version)
            prod_rmse = None
            decision = "promoted_first"
        else:
            print("No Production model exists and fallback_to_first=false — skipping promotion")
            decision = "no_production_no_fallback"
            prod_rmse = None
    else:
        try:
            prod_model = load_production_model(client, prod_version)
            prod_preds = prod_model.predict(X_test)
            prod_rmse = rmse(y_test, prod_preds)
            print(f"Production  RMSE on test set: {prod_rmse:.4f}  (version {prod_version.version})")

            relative_improvement = (prod_rmse - candidate_rmse) / prod_rmse
            print(f"Relative RMSE improvement: {relative_improvement:.4f}  (threshold={threshold})")

            candidate_version = get_latest_candidate_version(client, run_id)

            if relative_improvement >= threshold:
                promote_to_production(client, run_id, candidate_version)
                decision = "promoted"
            else:
                reject_candidate(client, candidate_version)
                decision = "rejected"
        except Exception as e:
            print(f"Could not load Production model for comparison: {e}")
            print("Promoting candidate as fallback")
            candidate_version = get_latest_candidate_version(client, run_id)
            promote_to_production(client, run_id, candidate_version)
            prod_rmse = None
            decision = "promoted_fallback"

    # Write metrics report (consumed by DVC metrics + dashboard)
    REPORTS_DIR.mkdir(exist_ok=True)
    metrics = {
        "candidate_rmse": round(candidate_rmse, 4),
        "production_rmse": round(prod_rmse, 4) if prod_rmse is not None else None,
        "decision": decision,
        "run_id": run_id,
    }
    metrics_path = REPORTS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics written → {metrics_path}")
    print(f"Decision: {decision}")

    # Exit non-zero if rejected so the pipeline can gate the deploy step
    if decision == "rejected":
        sys.exit(1)


if __name__ == "__main__":
    main()
