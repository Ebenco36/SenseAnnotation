"""
ingest_routes.py
════════════════
FastAPI router that accepts a DOI + PDF URL from SenseBackend and returns a
fully structured annotation using the VaxScope Clinical-Longformer checkpoint.

Flow:
  POST /annotate/from-pdf  {doi, pdf_url, title?, abstract?}
    → download PDF (if pdf_url provided)
    → extract title / abstract / full_text via PyMuPDF
    → run VaxScope classification  (disease, topic, study_type, …)
    → run hybrid regex+QA extraction  (num_studies, num_participants, date_of_last_lit)
    → return IngestResponse with field names in SenseAnnotation schema
"""
from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from annotation_modeling.pdf_extractor import fetch_and_extract
from annotation_modeling.vaxscope_adapter import annotate

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/annotate", tags=["ingest"])


# ── Request / Response schemas ────────────────────────────────────────────────

class IngestRequest(BaseModel):
    doi: str = Field(..., description="DOI of the paper (used as identifier in the response).")
    pdf_url: Optional[str] = Field(None, description="Direct link to the PDF file.")
    title: Optional[str] = Field(None, description="Paper title (used if PDF fetch fails or is not provided).")
    abstract: Optional[str] = Field(None, description="Paper abstract (used if PDF fetch fails or is not provided).")


class IngestResponse(BaseModel):
    doi: str
    prediction_status: str
    disease: str
    revised_topic: list[str]
    revised_study_type: list[str]
    revised_review_type: list[str]
    revised_population: list[str]
    revised_outcome: list[str]
    num_studies: Optional[str]
    num_participants: Optional[str]
    date_of_last_lit: Optional[str]
    extraction_methods: dict[str, str]
    extraction_confidence: dict[str, float] = {}
    extraction_evidence: dict[str, str] = {}
    source: str = Field(description="'pdf' | 'metadata_only' | 'metadata_only_pdf_failed'")


# ── Route ─────────────────────────────────────────────────────────────────────

@router.post("/from-pdf", response_model=IngestResponse)
def annotate_from_pdf(request: IngestRequest) -> IngestResponse:
    """Annotate a paper from a DOI + PDF URL.

    SenseBackend sends ``{doi, pdf_url}`` (with optional ``title`` and
    ``abstract``).  This endpoint:
      1. Downloads and parses the PDF to extract full text.
      2. Runs the VaxScope Clinical-Longformer classifier for 6 semantic fields.
      3. Runs the hybrid regex+QA extractor for 3 numeric/date slots.
      4. Returns a structured annotation in SenseAnnotation field-name format.

    If the PDF cannot be fetched, classification falls back to whatever
    ``title`` and ``abstract`` were supplied.
    """
    title    = (request.title    or "").strip()
    abstract = (request.abstract or "").strip()
    full_text: str | None = None
    source = "metadata_only"

    if request.pdf_url:
        try:
            content = fetch_and_extract(request.pdf_url)
            full_text = content.full_text
            source = "pdf"
            if not title and content.title:
                title = content.title
            if not abstract and content.abstract:
                abstract = content.abstract
            logger.info(
                "PDF fetched for %s — %d chars extracted", request.doi, len(full_text)
            )
        except Exception as exc:
            logger.warning("PDF fetch/extract failed for %s: %s", request.doi, exc)
            source = "metadata_only_pdf_failed"

    if not title and not abstract and not full_text:
        raise HTTPException(
            status_code=422,
            detail=(
                "Cannot annotate: no title, abstract, or PDF content available. "
                "Provide at least one of: pdf_url, title, abstract."
            ),
        )

    try:
        annotation = annotate(title=title, abstract=abstract, full_text=full_text)
    except Exception as exc:
        logger.exception("VaxScope inference failed for %s", request.doi)
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return IngestResponse(
        doi=request.doi,
        prediction_status="predicted",
        disease=annotation.disease,
        revised_topic=annotation.revised_topic,
        revised_study_type=annotation.revised_study_type,
        revised_review_type=annotation.revised_review_type,
        revised_population=annotation.revised_population,
        revised_outcome=annotation.revised_outcome,
        num_studies=annotation.num_studies,
        num_participants=annotation.num_participants,
        date_of_last_lit=annotation.date_of_last_lit,
        extraction_methods=annotation.extraction_methods,
        extraction_confidence=annotation.extraction_confidence,
        extraction_evidence=annotation.extraction_evidence,
        source=source,
    )
