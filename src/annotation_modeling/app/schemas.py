"""Pydantic request/response models for the Annotation Model Service."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from .field_mapping import clean_payload


# ── Request models ────────────────────────────────────────────────────────────

class PredictRequest(BaseModel):
    """Single paper to annotate.

    Supply either a pre-formatted ``input_text`` or (``title`` + ``abstract``).
    If both are given, ``input_text`` takes precedence.
    """
    primary_id: Optional[str | int] = Field(None, description="Internal paper ID")
    doi:        Optional[str]       = Field(None, description="DOI of the paper")
    title:      Optional[str]       = Field(None, description="Paper title")
    abstract:   Optional[str]       = Field(None, description="Paper abstract")
    input_text: Optional[str]       = Field(None, description="Pre-formatted input (overrides title+abstract)")
    journal:    Optional[str]       = None
    year:       Optional[str | int] = None
    source:     Optional[str]       = None

    def to_row(self) -> dict:
        """Convert to the internal dict format expected by predict_rows()."""
        text = self.input_text
        if not text:
            parts: list[str] = []
            if self.title:
                parts.append(f"Title: {self.title}")
            if self.abstract:
                parts.append(f"Abstract: {self.abstract}")
            text = "\n\n".join(parts)
        return {
            "primary_id": self.primary_id,
            "doi":        self.doi,
            "title":      self.title,
            "abstract":   self.abstract,
            "input_text": text,
            "journal":    self.journal,
            "year":       self.year,
            "source":     self.source,
        }


class BatchPredictRequest(BaseModel):
    papers:       list[PredictRequest] = Field(..., description="List of papers to annotate")
    abstain_below: float               = Field(0.45, ge=0.0, le=1.0,
                                               description="Confidence threshold — abstain if below this")


# ── Response models ───────────────────────────────────────────────────────────

class AnnotationLabels(BaseModel):
    """Clean field names as they should appear in model output."""
    # ── Core semantic fields ─────────────────────────────────────────────────
    disease:          Optional[str]  = None
    population:       list[str]      = []
    topic:            list[str]      = []
    outcome:          list[str]      = []
    study_type:       list[str]      = []
    review_type:      list[str]      = []
    other_diseases:   list[str]      = []
    # ── Structured extraction fields ─────────────────────────────────────────
    num_studies:      Optional[str]  = None
    num_participants: Optional[str]  = None
    date_of_last_lit: Optional[str]  = None


class PredictResponse(BaseModel):
    primary_id:         Optional[str | int] = None
    doi:                Optional[str]       = None
    prediction_status:  str                           # "predicted" | "abstained"
    overall_confidence: float
    abstained:          bool
    labels:             Optional[AnnotationLabels] = None

    @classmethod
    def from_prediction(cls, pred: dict) -> "PredictResponse":
        payload = pred.get("normalized_payload")
        labels: Optional[AnnotationLabels] = None
        if payload and not pred["abstained"]:
            cleaned = clean_payload(payload)
            # Build AnnotationLabels — ignore any unexpected keys gracefully
            valid_fields = AnnotationLabels.model_fields.keys()
            filtered = {k: v for k, v in cleaned.items() if k in valid_fields}
            labels = AnnotationLabels(**filtered)
        return cls(
            primary_id=pred.get("primary_id"),
            doi=pred.get("doi"),
            prediction_status=pred["prediction_status"],
            overall_confidence=pred["overall_confidence"],
            abstained=pred["abstained"],
            labels=labels,
        )


class BatchPredictResponse(BaseModel):
    predictions: list[PredictResponse]
    total:       int
    predicted:   int
    abstained:   int


class ModelInfoResponse(BaseModel):
    loaded:    bool
    model_dir: Optional[str] = None
    backbone:  Optional[str] = None
    version:   Optional[str] = None
