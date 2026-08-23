"""FastAPI service: RUL prediction + live host metrics for the dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import config
from .collector import collect_system_metrics
from .data import load_test
from .features import engineer_features
from .predict import RULPredictor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = RULPredictor() if config.MODEL_PATH.exists() else None
    yield


app = FastAPI(
    title="Server RUL Prediction API",
    version="2.0.0",
    description=(
        "Predicts Remaining Useful Life from the trained model's engineered feature schema "
        "(C-MAPSS FD001), and reports live host system metrics for the dashboard."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def get_predictor() -> RULPredictor:
    predictor = getattr(app.state, "predictor", None)
    if predictor is None:
        if not config.MODEL_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model not trained yet — run `make train` (or `python -m "
                "rul_maintenance.train`), then restart the API.",
            )
        predictor = RULPredictor()
        app.state.predictor = predictor
    return predictor


class PredictRequest(BaseModel):
    features: dict[str, float] = Field(
        ..., description="Feature name -> value, matching the schema from GET /schema."
    )


class PredictResponse(BaseModel):
    predicted_rul: float
    unit: str = "cycles"


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": config.MODEL_PATH.exists()}


@app.get("/schema")
def schema():
    predictor = get_predictor()
    return {"feature_names": predictor.feature_cols, "window": predictor.window}


@app.post("/predict_rul", response_model=PredictResponse)
def predict_rul(payload: PredictRequest):
    predictor = get_predictor()
    try:
        prediction = predictor.predict_from_features(payload.features)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PredictResponse(predicted_rul=prediction)


@lru_cache(maxsize=1)
def _demo_pool() -> pd.DataFrame:
    """The held-out C-MAPSS test engines, engineered with the trained scaler, one row per
    engine (its most recent recorded cycle) — real feature vectors with real ground-truth RUL,
    so the dashboard can demo predictions without needing a live sensor feed."""
    predictor = get_predictor()
    df = load_test()
    df_feat, _, _ = engineer_features(df, predictor.sensor_cols, scaler=predictor.scaler, window=predictor.window)
    return df_feat.sort_values("cycle").groupby("engine_id").tail(1).reset_index(drop=True)


@app.get("/demo/sample")
def demo_sample():
    predictor = get_predictor()
    pool = _demo_pool()
    row = pool.sample(1).iloc[0]
    return {
        "engine_id": int(row["engine_id"]),
        "features": {c: float(row[c]) for c in predictor.feature_cols},
        "true_rul": float(row["RUL"]),
    }


@app.get("/metrics/live")
def metrics_live():
    return collect_system_metrics()
