"""Aplicação FastAPI para inferência de churn."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from churn.api.middleware import LatencyMiddleware
from churn.api.predictor import PredictorBundle, load_bundle, predict_one
from churn.api.schemas import CustomerFeatures, HealthResponse, PredictionResponse
from churn.logging_conf import configure_logging, get_logger

configure_logging()
logger = get_logger("churn.api")

_bundle: PredictorBundle | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _bundle
    try:
        _bundle = load_bundle()
    except FileNotFoundError as err:
        logger.warning(
            "Artefatos do modelo não encontrados; API responde /health mas falha em /predict.",
            extra={"error": str(err)},
        )
        _bundle = None
    yield
    _bundle = None


app = FastAPI(
    title="Churn Prediction API",
    description="API de inferência (MLP PyTorch) para previsão de churn em telecom.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(LatencyMiddleware)


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    loaded = _bundle is not None
    return HealthResponse(
        status="ok",
        model_loaded=loaded,
        model_version=_bundle.version if loaded else None,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(features: CustomerFeatures) -> PredictionResponse:
    if _bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo não carregado. Treine os artefatos com `make train`.",
        )
    result = predict_one(_bundle, features.model_dump())
    return PredictionResponse(**result)
