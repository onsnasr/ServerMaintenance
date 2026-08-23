# ServerMaintenance — Predictive Maintenance with MLOps

A Remaining Useful Life (RUL) prediction service: an XGBoost model trained on sensor
telemetry, served behind a FastAPI backend, visualized on a live dashboard.

## Honest framing

This project uses NASA's **C-MAPSS turbofan-engine degradation dataset** (FD001 subset —
100 simulated engines run to failure) as a stand-in for "server telemetry". It is *not*
trained on real server hardware failures. The reason it's a reasonable stand-in: both are
the same underlying ML problem — a multivariate sensor time series feeding a regression
model that predicts cycles-until-failure — so the pipeline (feature engineering, training,
serving, evaluation) transfers directly to real server metrics if you swap the data source.

The dashboard is honest about this split:
- **Live host metrics (CPU/RAM/disk/temperature)** are real, collected from the machine
  running the API via [`psutil`](https://github.com/giampaolo/psutil) (`GET /metrics/live`).
- **The RUL prediction** is demoed against real, held-out C-MAPSS test engines
  (`GET /demo/sample` returns one real feature vector + its true RUL; the dashboard then
  calls `POST /predict_rul` on it) — not synthetic random numbers.

## Architecture

```
data/raw/CMaps/*.txt  (NASA C-MAPSS FD001, vendored)
        │
        ▼
 rul_maintenance.data          load + label RUL per engine
        │
        ▼
 rul_maintenance.features      scale sensors, rolling-window stats, no leakage
        │
        ▼
 rul_maintenance.train         XGBoost regressor → models/rul_model.joblib
        │                      (model + scaler + feature schema, one artifact)
        ▼
 rul_maintenance.predict       shared inference wrapper
        │
        ▼
 rul_maintenance.api (FastAPI) ── /predict_rul  /demo/sample  /schema
        │                     └─ /metrics/live  (real psutil host metrics)
        ▼
 frontend/main.html            dashboard (fetches the above, Chart.js, vendored locally)
```

## Quickstart

```bash
make install   # pip install -e ".[dev]"
make train     # trains the model into models/rul_model.joblib (~10s)
make test      # pytest — trains a throwaway model as part of the fixtures
make serve     # API on http://127.0.0.1:8000 (docs at /docs)
make frontend  # dashboard on http://127.0.0.1:8080/main.html
```

Or with Docker:

```bash
docker compose up --build   # API on :8000 (trains the model in the image build step), dashboard on :8080
```

To see the fairer, held-out-*engine* generalization metric (as opposed to the training
script's random row-split validation number):

```bash
make evaluate   # writes models/test_set_metrics.json
```

## API

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Liveness + whether a model is loaded |
| `/schema` | GET | Ordered feature names the model expects |
| `/predict_rul` | POST | `{"features": {name: value, ...}}` → `{"predicted_rul": ..., "unit": "cycles"}` |
| `/demo/sample` | GET | A real held-out test engine's feature vector + ground-truth RUL |
| `/metrics/live` | GET | Real CPU/RAM/disk/network/temperature from the host running the API |

Interactive docs (Swagger UI) are served at `/docs` once the API is running.

## What was actually broken in the original prototype (and fixed here)

This started as a rough first MLOps project and had several real bugs, not just missing
polish:

- **Target leakage**: the feature set fed to the model included `RUL_norm` (RUL divided by
  its own max — literally a transform of the label) and `cycle_ratio` (computed from each
  engine's *final* cycle count, unknowable at real inference time). Both are removed;
  `cycle` (legitimately known online) is used instead. See `features.py`'s docstring.
- **Wrong training data**: due to a script overwriting `processed_dataset.csv` with test-set
  output, the model was actually being trained on features derived from the *test* set, not
  the training set. `train.py` now loads `data/raw/CMaps/train_FD001.txt` directly.
  Fixing this alone raised held-out-engine R² substantially (see `docs/model_card.md`).
  Applying the standard C-MAPSS RUL-capping trick (`config.RUL_CAP`, Heimes 2008) took it
  further: R² 0.55 → 0.77, RMSE 27.8 → 19.8 cycles on the official test set.
- **Broken scaler usage**: the original inference path (`rul_pipeline.py`) fit a *new*
  `StandardScaler` on every single incoming request — scaling one row against itself always
  gives all-zeros. The scaler is now fit once during training and persisted with the model.
  (See `test_engineer_features_reuses_a_fitted_scaler_without_refitting` in `tests/`.)
- **No model artifact, no reproducibility**: `rul_xgb_model.pkl` was gitignored but nothing
  generated it. `make train` (and the Docker build) now reproduces it deterministically from
  vendored raw data.
- **Fake data everywhere it counted**: `server_feature_collector.py` returned 112 random
  floats; the dashboard sent 112 dummy floats to the API on every load. Replaced per the
  "Honest framing" section above.
- **A fake login page** (`frontend/index.html`) collected a server IP/username/password into
  `localStorage` and did nothing with them — it never actually authenticated or connected to
  anything, just redirected. Removed; the app no longer pretends to reach a remote server via
  SSH-style credentials — `main.html` is now the only page, and it reports the *local* host's
  real metrics.
- **Hardcoded Windows paths** (`C:\MLOPS\Maintenance\...`) throughout the original scripts.
  All paths now come from `config.py`, relative to the repo root.
- **Chart.js loaded from a CDN** with no fallback — if that request failed, the inline
  `<script>` threw before it ever reached the real API calls, so the whole dashboard went
  blank with no diagnostic. It's vendored locally now (`frontend/vendor/`).
- **Large generated/derivative files committed to git** (`processed_dataset.csv` 24 MB,
  `train_features.npy` 11 MB, plus three unused C-MAPSS subsets FD002–FD004, ~18 MB) —
  removed; only the FD001 raw files this project actually uses are vendored, and everything
  derived is regenerated by the pipeline (see `.gitignore`).

## Known limitations (still true after the rebuild)

- Trained on a synthetic aircraft-engine benchmark, not real server failure data — see
  `docs/model_card.md` for the full discussion and validation numbers.
- The API's `/predict_rul` expects a feature vector matching the trained schema (rolling
  statistics require a short window of history), not a single raw live reading — that's what
  `/demo/sample` and `RULPredictor.predict_from_history()` are for. Wiring up genuine
  streaming inference from a live time series is the natural next step (see below).

## Project layout

```
src/rul_maintenance/   the package: config, data, features, train, predict, collector, api
scripts/               evaluate_on_test_set.py (fair held-out-engine metrics)
tests/                 pytest — unit tests + a real train→predict→API integration test
data/raw/CMaps/        vendored NASA C-MAPSS FD001 files (train/test/RUL + readme)
models/                generated: rul_model.joblib, metrics.json (gitignored, `make train`)
docs/model_card.md     generated: metrics + limitations (`make train`)
frontend/               main.html dashboard + vendored Chart.js
```

## Possible next steps

- Held-out-*engine* cross-validation instead of a single train/test split, to get an error
  bar on the generalization metric rather than one number.
- A real `collect → buffer last N cycles → predict` streaming path using
  `RULPredictor.predict_from_history`, instead of the demo-sample flow.
- Track experiments (params/metrics per run) with MLflow instead of the current single
  `models/metrics.json`, once there's more than one model version to compare.
