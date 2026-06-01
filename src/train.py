"""
Train a LightGBM regressor, log everything to MLflow @ DagsHub,
and register the model as a new candidate version.

Run:
    python src/train.py
"""

import os
from pathlib import Path

import joblib
import lightgbm as lgb
import mlflow
import mlflow.lightgbm
import numpy as np
import pandas as pd
import yaml
from mlflow.tracking import MlflowClient
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from features import get_feature_cols

PARAMS_PATH = Path(__file__).parent.parent / "params.yaml"
PROC_DIR = Path(__file__).parent.parent / "data" / "processed"
MODEL_DIR = Path(__file__).parent.parent / "models" / "candidate"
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
        print(f"MLflow tracking → {tracking_uri}")
    else:
        # Local fallback for development
        mlflow.set_tracking_uri("mlruns")
        print("MLflow tracking → local mlruns/")

    mlflow.set_experiment("demand-forecasting")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-8))) * 100
    return {"rmse": rmse, "mae": mae, "r2": r2, "mape": mape}


def main() -> None:
    params = load_params()
    target = params["features"]["target_col"]
    train_params = params["train"]

    train_df = pd.read_parquet(PROC_DIR / "train.parquet")
    val_df = pd.read_parquet(PROC_DIR / "val.parquet")

    feature_cols = get_feature_cols(train_df, target)
    X_train, y_train = train_df[feature_cols].values, train_df[target].values
    X_val, y_val = val_df[feature_cols].values, val_df[target].values

    print(f"Training on {X_train.shape[0]} samples, {X_train.shape[1]} features")

    setup_mlflow()

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        print(f"MLflow run: {run_id}")

        # Log params
        mlflow.log_params(
            {
                "n_estimators": train_params["n_estimators"],
                "learning_rate": train_params["learning_rate"],
                "max_depth": train_params["max_depth"],
                "num_leaves": train_params["num_leaves"],
                "min_child_samples": train_params["min_child_samples"],
                "subsample": train_params["subsample"],
                "colsample_bytree": train_params["colsample_bytree"],
                "reg_alpha": train_params["reg_alpha"],
                "reg_lambda": train_params["reg_lambda"],
                "n_train_rows": len(X_train),
                "n_val_rows": len(X_val),
                "n_features": len(feature_cols),
            }
        )
        mlflow.log_param("feature_names", ",".join(feature_cols))

        model = lgb.LGBMRegressor(
            n_estimators=train_params["n_estimators"],
            learning_rate=train_params["learning_rate"],
            max_depth=train_params["max_depth"],
            num_leaves=train_params["num_leaves"],
            min_child_samples=train_params["min_child_samples"],
            subsample=train_params["subsample"],
            colsample_bytree=train_params["colsample_bytree"],
            reg_alpha=train_params["reg_alpha"],
            reg_lambda=train_params["reg_lambda"],
            random_state=train_params["random_state"],
            verbose=-1,
        )

        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(50)],
        )

        # Metrics on val set
        val_preds = model.predict(X_val)
        val_metrics = compute_metrics(y_val, val_preds)
        mlflow.log_metrics({f"val_{k}": v for k, v in val_metrics.items()})

        # Metrics on train set
        train_preds = model.predict(X_train)
        train_metrics = compute_metrics(y_train, train_preds)
        mlflow.log_metrics({f"train_{k}": v for k, v in train_metrics.items()})

        print(f"Val RMSE: {val_metrics['rmse']:.2f}  MAE: {val_metrics['mae']:.2f}  R²: {val_metrics['r2']:.4f}")

        # Log feature importances as artifact
        fi = pd.DataFrame(
            {"feature": feature_cols, "importance": model.feature_importances_}
        ).sort_values("importance", ascending=False)
        fi_path = "/tmp/feature_importance.csv"
        fi.to_csv(fi_path, index=False)
        mlflow.log_artifact(fi_path, "feature_importance")

        # Log model + register candidate
        mlflow.lightgbm.log_model(
            model,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

        # Save candidate locally so evaluate.py can load it without MLflow
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        meta = {"run_id": run_id, "feature_cols": feature_cols, "target": target}
        joblib.dump({"model": model, "meta": meta}, MODEL_DIR / "model.pkl")
        print(f"Saved candidate → {MODEL_DIR / 'model.pkl'}")

        # Tag the run as a candidate
        client = MlflowClient()
        client.set_tag(run_id, "stage", "candidate")

        # Persist run_id for downstream stages
        (Path(__file__).parent.parent / "reports").mkdir(exist_ok=True)
        with open(Path(__file__).parent.parent / "reports" / "train_run_id.txt", "w") as f:
            f.write(run_id)

        print(f"Done. Run ID: {run_id}")


if __name__ == "__main__":
    main()
