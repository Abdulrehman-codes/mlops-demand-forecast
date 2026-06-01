# End-to-End MLOps System — Auto-Retraining Demand Forecast Pipeline

> **Every box in this architecture runs automatically on free infrastructure.**

A production ML lifecycle for electricity demand forecasting: data ingestion → versioning → training → experiment tracking → registry with gated promotion → containerized inference API → drift monitoring → automated retraining → live dashboard.

---

## Architecture

```
            (cron: weekly)                     (cron: daily / drift trigger)
                  |                                          |
    [Open-Meteo Ingest] ──► raw data (DVC/DagsHub) ──► [Train LightGBM]
                                                               │
                                                      [MLflow Experiment Log]
                                                               │
                                              [Eval Gate: candidate vs. Production]
                                                     │                    │
                                              beats threshold?           reject
                                                     │                 (archived)
                                          [Promote to Production]
                                                     │
                                          [Render Deploy trigger]
                                                     │
                                    [FastAPI /predict ← loads Production model]
                                                     │
                                         [Request inputs + predictions logged]
                                                     │
                                    [Evidently Drift Job (daily)]
                                          drift > threshold?
                                                YES │
                                    [Dispatch retrain via repository_dispatch]
                                                     │
                                    [Streamlit Dashboard (Community Cloud)]
                                    shows: versions · metrics · drift · live test
```

---

## The two features reviewers skim for

### 1. Promotion gate
`src/evaluate.py` scores the candidate model on a fixed holdout test set and compares it against the current Production model's RMSE. The candidate is promoted **only if** it improves RMSE by at least `evaluate.improvement_threshold` (default 1%). A worse candidate is immediately archived in the registry. No silent model downgrades.

### 2. Drift → retrain loop
`monitor.yml` runs Evidently daily. If data drift share exceeds `monitor.drift_threshold` **or** performance degrades by more than `monitor.performance_degradation`, it dispatches a `repository_dispatch` event that triggers the full `pipeline.yml` — ingest → train → evaluate → promote → deploy. The loop is fully automated and closes on its own.

---

## Stack

| Layer | Tool | Hosting |
|---|---|---|
| Language | Python 3.11 | — |
| Model | LightGBM regression | — |
| Data versioning | DVC | DagsHub (free) |
| Experiment tracking + registry | MLflow | DagsHub (free) |
| Orchestration / CI-CD | GitHub Actions | GitHub (free) |
| Inference API | FastAPI + Docker | Render (free) |
| Drift monitoring | Evidently | GitHub Actions |
| Dashboard | Streamlit | Community Cloud (free) |

---

## Repo structure

```
/data                        # DVC pointer files only — no raw data in git
/src
  ingest.py                  # Open-Meteo pull → validate → DVC add
  features.py                # cyclical encodings, lag features, time split
  train.py                   # LightGBM + MLflow logging + registry
  evaluate.py                # holdout eval, promotion gate
  monitor.py                 # Evidently drift + performance check
  serve/
    app.py                   # FastAPI — loads Production model from registry
    schemas.py               # Pydantic request/response models
/dashboard
  app.py                     # Streamlit — metrics, runs, drift, live predict
/.github/workflows
  ci.yml                     # lint + tests on PRs
  pipeline.yml               # ingest → train → eval → (promote) → deploy
  monitor.yml                # daily drift check → dispatch retrain
/infra
  Dockerfile                 # for the FastAPI service
  render.yaml                # Render deploy config
/tests
  test_ingest.py
  test_features.py
dvc.yaml                     # DVC stage definitions
params.yaml                  # hyperparams + thresholds
```

---

## Quick start (local)

```bash
# 1. Clone and install
git clone https://github.com/<you>/<repo>.git
cd <repo>
pip install -r requirements.txt

# 2. Set credentials
export DAGSHUB_USERNAME=<your-dagshub-username>
export DAGSHUB_REPO_NAME=<your-repo-name>
export DAGSHUB_USER_TOKEN=<your-dagshub-token>

# 3. Initialise DVC and configure remote
dvc init
dvc remote add -d dagshub https://dagshub.com/$DAGSHUB_USERNAME/$DAGSHUB_REPO_NAME.dvc
dvc remote modify dagshub --local auth basic
dvc remote modify dagshub --local user $DAGSHUB_USERNAME
dvc remote modify dagshub --local password $DAGSHUB_USER_TOKEN

# 4. Run the full pipeline
dvc repro

# 5. Serve the API locally
uvicorn src.serve.app:app --reload --port 8000

# 6. Run the dashboard
streamlit run dashboard/app.py
```

---

## GitHub Actions secrets required

| Secret | Description |
|---|---|
| `DAGSHUB_USERNAME` | Your DagsHub username |
| `DAGSHUB_REPO_NAME` | Your DagsHub / GitHub repo name |
| `DAGSHUB_USER_TOKEN` | DagsHub access token (Settings → Tokens) |
| `RENDER_SERVICE_ID` | Render service ID (from Render dashboard URL) |
| `RENDER_API_KEY` | Render API key (Account → API Keys) |

---

## Live links

| Service | URL |
|---|---|
| FastAPI inference | `https://<your-render-service>.onrender.com` |
| Streamlit dashboard | `https://<your-app>.streamlit.app` |
| MLflow tracking | `https://dagshub.com/<you>/<repo>.mlflow` |
| DVC remote | `https://dagshub.com/<you>/<repo>.dvc` |

---

## Running tests

```bash
pytest tests/ -v --tb=short
```

---

## params.yaml — key knobs

```yaml
evaluate:
  improvement_threshold: 0.01   # candidate must beat prod RMSE by >=1%

monitor:
  drift_threshold: 0.15         # PSI/JS share above this triggers retrain
  performance_degradation: 0.10 # RMSE increase >10% triggers retrain
```
