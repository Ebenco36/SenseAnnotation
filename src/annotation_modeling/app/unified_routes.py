"""
unified_routes.py
══════════════════
Model-agnostic annotation endpoints.

  GET  /models       — list every registered model with metadata + availability
  POST /annotate     — annotate a paper using whichever model the caller selects
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from annotation_modeling.model_registry import AnnotationResult, available_names, get, list_all
from annotation_modeling.pdf_extractor import fetch_and_extract

logger = logging.getLogger(__name__)

router = APIRouter(tags=["models"])


# ── Schemas ───────────────────────────────────────────────────────────────────

class AnnotateRequest(BaseModel):
    model:    str            = Field(..., description="Model name — see GET /models for available options.")
    doi:      str            = Field(..., description="Paper DOI — echoed in the response as the paper identifier.")
    pdf_url:  Optional[str]  = Field(None, description="Direct PDF link. Downloaded and parsed for full-text extraction.")
    title:    Optional[str]  = Field(None, description="Paper title (used when PDF is unavailable).")
    abstract: Optional[str]  = Field(None, description="Paper abstract (used when PDF is unavailable).")
    full_text_override: Optional[str] = Field(
        None,
        description=(
            "Pre-extracted, section-sliced text (e.g. methods+results, references "
            "already discarded) to use directly instead of downloading pdf_url. "
            "Takes priority over pdf_url when both are present — avoids re-downloading "
            "and re-extracting a PDF the caller has already processed."
        ),
    )


class AnnotateResponse(BaseModel):
    doi:               str
    model_used:        str
    prediction_status: str              # "predicted" | "abstained"
    disease:           Optional[str]    = None
    population:        list[str]        = []
    topic:             list[str]        = []
    outcome:           list[str]        = []
    study_type:        list[str]        = []
    review_type:       list[str]        = []
    other_diseases:    list[str]        = []
    num_studies:       Optional[str]    = None
    num_participants:  Optional[str]    = None
    date_of_last_lit:  Optional[str]    = None
    extraction_methods: dict[str, str]  = {}
    extraction_confidence: dict[str, float] = {}
    extraction_evidence: dict[str, str] = {}
    amstar2:           Optional[dict[str, Any]] = None
    amstar2_overall_rating: Optional[str] = None
    confidence:        float            = 1.0
    source:            str              = "metadata_only"


# ── Routes ────────────────────────────────────────────────────────────────────

@router.get("/models", response_model=list[dict[str, Any]])
def list_models() -> list[dict[str, Any]]:
    """Return every registered model with its name, description, backbone, and availability status."""
    return list_all()


@router.post("/annotate", response_model=AnnotateResponse)
def annotate(request: AnnotateRequest) -> AnnotateResponse:
    """Annotate a paper using the specified model.

    - Provide ``full_text_override`` when you've already downloaded and
      section-sliced the PDF (e.g. SenseBackend's PdfFullTextService) — skips
      this service re-downloading/re-extracting the same PDF on every call.
    - Otherwise provide ``pdf_url`` for full-text extraction (downloaded server-side).
    - Falls back gracefully to ``title`` + ``abstract`` if neither is available
      or PDF fetch fails.
    - Use ``GET /models`` to see which models are currently available.
    """
    # Resolve model
    try:
        model = get(request.model)
    except KeyError:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unknown model '{request.model}'. "
                f"Available: {available_names() or ['(none loaded yet)']}"
            ),
        )
    if not model.is_available():
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model '{request.model}' is registered but not currently available. "
                "Check checkpoint path / ANNOTATION_MODEL_DIR and restart."
            ),
        )

    # Gather text — prefer a pre-extracted override, else fetch PDF if url provided
    title     = (request.title    or "").strip()
    abstract  = (request.abstract or "").strip()
    full_text: str | None = None
    source    = "metadata_only"

    if request.full_text_override:
        full_text = request.full_text_override.strip()
        source    = "full_text_override"
        logger.info("Using full_text_override for %s — %d chars", request.doi, len(full_text))
    elif request.pdf_url:
        try:
            content   = fetch_and_extract(request.pdf_url)
            full_text = content.full_text
            source    = "pdf"
            if not title    and content.title:    title    = content.title
            if not abstract and content.abstract: abstract = content.abstract
            logger.info("PDF extracted for %s — %d chars", request.doi, len(full_text))
        except Exception as exc:
            logger.warning("PDF fetch failed for %s (%s): %s", request.doi, request.model, exc)
            source = "metadata_only_pdf_failed"

    if not title and not abstract and not full_text:
        raise HTTPException(
            status_code=422,
            detail="Cannot annotate: provide at least one of pdf_url, title, or abstract.",
        )

    # Inference
    try:
        result: AnnotationResult = model.annotate(
            title=title, abstract=abstract, full_text=full_text
        )
    except Exception as exc:
        logger.exception("Inference failed — model=%s doi=%s", request.model, request.doi)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return AnnotateResponse(
        doi=request.doi,
        model_used=result.model_name,
        prediction_status="abstained" if result.abstained else "predicted",
        disease=result.disease,
        population=result.population,
        topic=result.topic,
        outcome=result.outcome,
        study_type=result.study_type,
        review_type=result.review_type,
        other_diseases=result.other_diseases,
        num_studies=result.num_studies,
        num_participants=result.num_participants,
        date_of_last_lit=result.date_of_last_lit,
        extraction_methods=result.extraction_methods,
        extraction_confidence=result.extraction_confidence,
        extraction_evidence=result.extraction_evidence,
        amstar2=result.amstar2,
        amstar2_overall_rating=result.amstar2_overall_rating,
        confidence=result.confidence,
        source=source,
    )
