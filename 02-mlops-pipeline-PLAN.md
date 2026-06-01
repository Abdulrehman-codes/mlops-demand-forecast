# Project 2 — End-to-End MLOps System (Auto-Retraining Pipeline)

> **How to use this file:** Hand it to Claude Code as the project spec. The stack
> is decided. Build phase by phase; each phase's "Acceptance" block is the
> definition of done. The goal of this project is the *pipeline*, not the model —
> a deliberately simple model is fine if the lifecycle around it is production-grade.

---

## 1. What it is
A complete production ML lifecycle running entirely on free infrastructure:
data ingestion → versioning → training → experiment tracking → registry with
gated promotion → containerized inference API → drift monitoring → automated
retraining → live dashboard. Fully automated through GitHub Actions.

## 2. Use case (decided)
**Energy / demand forecasting** on a public, *refreshable* source so the
"retrain on new data" story is real, not faked. Use the **Open-Meteo** API
(free, no key) to pull recent weather + a derived load/consumption target, or a
public hourly electricity-demand dataset that updates. The point: new data
genuinely arrives over time, so scheduled retraining is meaningful.

> Swappable: any tabular/time-series problem with a refreshing public source
> works. Keep the target simple (regression or binary).

## 3. Why it's a portfolio centerpiece
This is the "I run production ML, not just notebooks" proof. It shows CI/CD for
ML, model governance (promotion gates), reproducibility (data + model
versioning), and observability (drift + performance monitoring) — the things
that separate an ML engineer from someone who can call `.fit()`.

## 4. Goals / Non-goals
**Goals:** one command (or one push) reproduces the full pipeline; models are
versioned and promoted only when they beat the current production model on a
holdout; inference is a deployed API; drift is detected and triggers retraining;
a dashboard shows it all.
**Non-goals:** deep model accuracy chasing, distributed training, GPU,
feature-store infra. Keep the model boring; make the system excellent.

## 5. Tech stack (decided)
- **Language:** Python 3.11.
- **Model:** LightGBM (regression). scikit-learn pipeline for preprocessing.
- **Data versioning:** DVC with **DagsHub** remote (free).
- **Tracking + registry:** MLflow hosted on **DagsHub** (free tracking server).
- **Orchestration / CI-CD:** GitHub Actions (free minutes) — no Airflow.
- **Inference:** FastAPI + Docker; deploy on Render free / HF Spaces.
- **Monitoring / drift:** Evidently (open source) for data + target drift and
  performance reports.
- **Dashboard:** Streamlit (Community Cloud, free) reading MLflow + Evidently
  outputs.
- **Scheduling:** GitHub Actions `schedule` (cron) for ingestion + drift checks.

## 6. Architecture
```
            (cron)                          (cron / drift trigger)
              |                                      |
   [Ingest job] --> raw data (DVC) --> [Train job] --> MLflow runs + model
                                              |
                                     [Eval gate] --beats prod?--> promote to "Production"
                                              |                        |
                                       [Build & deploy]          [Registry @ DagsHub]
                                              |
                                     [FastAPI inference API] <-- loads "Production" model
                                              |
                                     [Predictions + inputs logged]
                                              |
                                     [Drift job (Evidently)] --drift?--> trigger retrain
                                              |
                                     [Streamlit dashboard]
```

## 7. Repo structure
```
/data            # dvc-tracked pointers (no raw data in git)
/src
  ingest.py      # pull + validate fresh data, dvc add
  features.py    # preprocessing pipeline
  train.py       # train, log to MLflow, register candidate
  evaluate.py    # holdout eval, promotion gate logic
  serve/         # FastAPI app loading Production model
  monitor.py     # Evidently drift + performance, decide retrain
/dashboard
  app.py         # Streamlit
/.github/workflows
  ci.yml         # lint + tests on PR
  pipeline.yml   # ingest -> train -> eval -> (promote) -> deploy
  monitor.yml    # scheduled drift check -> dispatch retrain
/infra           # Dockerfile, render.yaml
/tests
dvc.yaml         # pipeline stages
params.yaml      # hyperparams + thresholds
README.md
```

## 8. Build plan (phased, ordered)

### Phase 0 — Repo, data, versioning
- [ ] Repo + DagsHub project linked; DVC remote configured.
- [ ] `ingest.py` pulls fresh data, validates schema, `dvc add` + push.
- [ ] `dvc.yaml` stages wired; `params.yaml` holds config.
- **Acceptance:** `dvc repro` reproduces data from scratch on a clean clone.

### Phase 1 — Training + experiment tracking
- [ ] `features.py` + `train.py`; log params, metrics, artifacts to MLflow@DagsHub.
- [ ] Register the trained model as a new candidate version.
- **Acceptance:** a training run appears in MLflow with metrics and a registered
  model version.

### Phase 2 — Evaluation + promotion gate
- [ ] `evaluate.py`: score candidate vs current Production on a fixed holdout.
- [ ] Promote candidate to "Production" stage only if it beats the gate
      threshold in `params.yaml`; otherwise keep current.
- **Acceptance:** a worse candidate is rejected; a better one is promoted, both
  reflected in the registry.

### Phase 3 — Inference API + container
- [ ] FastAPI service loads the current Production model from the registry.
- [ ] `/predict` validates input (Pydantic), returns prediction + model version.
- [ ] Log each request's inputs + output to a store (Postgres/Neon or file).
- [ ] Dockerfile; deploy to Render/HF.
- **Acceptance:** live `/predict` returns predictions and reports which model
  version served them.

### Phase 4 — CI/CD automation
- [ ] `ci.yml`: lint + tests on PRs.
- [ ] `pipeline.yml`: ingest → train → evaluate → promote → rebuild/redeploy,
      runnable on dispatch and on schedule.
- **Acceptance:** a manual workflow dispatch runs the whole chain green and, if
  the new model wins, the live API serves the new version.

### Phase 5 — Drift monitoring + auto-retrain
- [ ] `monitor.py` with Evidently: data drift, target drift, performance vs
      reference.
- [ ] `monitor.yml` scheduled; if drift exceeds threshold, dispatch `pipeline.yml`.
- **Acceptance:** injecting drifted data into the reference window triggers a
  retrain run automatically.

### Phase 6 — Dashboard + docs
- [ ] Streamlit dashboard: model versions, metric history, latest drift report,
      live prediction tester.
- [ ] README with architecture diagram, the promotion-gate logic, and live links.
- **Acceptance:** dashboard shows current Production model, its metrics, and the
  latest drift report.

## 9. Stretch goals
Champion/challenger shadow deployment; prediction-vs-actual backfill once ground
truth arrives; Slack alert on drift/promotion; cost/latency panel.

## 10. README / portfolio framing
Lead with the architecture diagram and the sentence "every box here runs
automatically on free infra." Call out the promotion gate and the drift→retrain
loop explicitly — reviewers skim for exactly those two.
