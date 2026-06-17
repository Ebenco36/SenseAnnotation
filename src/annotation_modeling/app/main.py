"""Annotation Model Service — FastAPI application.

Start locally:
    ANNOTATION_MODEL_DIR=outputs/models/pubmedbert_v1_xxx \
    uvicorn annotation_modeling.app.main:app --host 0.0.0.0 --port 8001

Or via the helper script:
    bash annotation_modeling/run_service.sh

Environment variables:
    ANNOTATION_MODEL_DIR   Path to the trained model directory (required for inference)
    SERVICE_PORT           Port to listen on (default: 8001)
    ABSTAIN_BELOW          Default abstain threshold (default: 0.45)
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .config_routes import router as config_router
from .ingest_routes import router as ingest_router
from .model_loader import loader
from .schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from .unified_routes import router as unified_router

# Import after app-local modules so model_loader is already in sys.modules
# when pubmedbert_model.py references it during self-registration.
import annotation_modeling.models  # noqa: F401 — triggers model self-registration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_ABSTAIN_BELOW = float(os.environ.get("ABSTAIN_BELOW", "0.45"))


# ── Application lifespan ──────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    from annotation_modeling.model_config_store import seed_defaults
    seed_defaults()
    logger.info("Annotation Model Service starting …")
    loader.load()
    if loader.is_loaded():
        logger.info("Model ready — service accepting requests.")
    else:
        logger.warning("No model loaded — /predict endpoints will return 503.")
    yield
    logger.info("Annotation Model Service shutting down …")
    loader.unload()


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Annotation Model Service",
    description=(
        "Systematic-review annotation service with pluggable model support. "
        "**GET /models** — list available models. "
        "**POST /annotate** — annotate a paper with any registered model (VaxScope, PubMedBERT, or your own). "
        "**POST /predict** / **POST /predict/batch** — PubMedBERT sliding-window classifier (legacy). "
        "**POST /annotate/from-pdf** — VaxScope via DOI + PDF URL (legacy). "
        "New models: add a file to `models/`, implement the protocol, call `register()`. "
        "Full text extracted server-side from PDF URLs via PyMuPDF."
    ),
    version="4.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(unified_router)
app.include_router(ingest_router)
app.include_router(config_router)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", tags=["meta"])
def health() -> dict:
    """Liveness probe — always returns 200 once the service is up."""
    return {"status": "ok", "model_loaded": loader.is_loaded()}


@app.get("/model/info", response_model=ModelInfoResponse, tags=["meta"])
def model_info() -> ModelInfoResponse:
    """Return metadata about the currently loaded model checkpoint."""
    info = loader.info()
    return ModelInfoResponse(**info)


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
def predict(request: PredictRequest) -> PredictResponse:
    """Annotate a single paper.

    Supply ``title`` + ``abstract`` (recommended) or a pre-formatted ``input_text``.
    Returns structured labels with clean field names (``population``, ``topic``, etc.).
    """
    _require_model()
    rows = [request.to_row()]
    try:
        results = loader.predict(rows, abstain_below=DEFAULT_ABSTAIN_BELOW)
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return PredictResponse.from_prediction(results[0])


@app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
def predict_batch(request: BatchPredictRequest) -> BatchPredictResponse:
    """Annotate a batch of papers in a single call.

    More efficient than calling ``/predict`` in a loop — the model processes
    all papers together.  Maximum recommended batch size: 64.
    """
    _require_model()
    if not request.papers:
        raise HTTPException(status_code=400, detail="papers list is empty")
    rows = [r.to_row() for r in request.papers]
    try:
        results = loader.predict(rows, abstain_below=request.abstain_below)
    except Exception as exc:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    predictions = [PredictResponse.from_prediction(r) for r in results]
    return BatchPredictResponse(
        predictions=predictions,
        total=len(predictions),
        predicted=sum(1 for p in predictions if not p.abstained),
        abstained=sum(1 for p in predictions if p.abstained),
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _require_model() -> None:
    if not loader.is_loaded():
        raise HTTPException(
            status_code=503,
            detail=(
                "Model not loaded. Set ANNOTATION_MODEL_DIR to the path of a "
                "trained model directory and restart the service."
            ),
        )
