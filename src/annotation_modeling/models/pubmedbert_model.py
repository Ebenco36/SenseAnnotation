"""
PubMedBERT + LoRA fine-tuned model — registered as 'pubmedbert'.

Weights loaded at service startup via the ModelLoader singleton.
Available only when ANNOTATION_MODEL_DIR is set and the checkpoint exists.
"""
from __future__ import annotations

from typing import Any

from annotation_modeling.app.field_mapping import clean_payload
from annotation_modeling.app.model_loader import loader
from annotation_modeling.model_registry import AnnotationResult, register

_ABSTAIN_BELOW = 0.45


class PubMedBERTModel:
    name = "pubmedbert"
    description = (
        "PubMedBERT (512 tokens, LoRA) with sliding-window full-text inference, "
        "fine-tuned on SenseAnnotation gold + weak-supervision labels. "
        "Best for broad systematic-review annotation across all disease areas."
    )

    def annotate(self, title: str, abstract: str, full_text: str | None) -> AnnotationResult:
        if not loader.is_loaded():
            raise RuntimeError(
                "PubMedBERT model not loaded. "
                "Set ANNOTATION_MODEL_DIR and restart the service."
            )
        input_text = full_text or f"Title: {title}\n\nAbstract: {abstract}"
        rows = [{
            "primary_id": None,
            "doi":        None,
            "title":      title,
            "abstract":   abstract,
            "input_text": input_text,
        }]
        results = loader.predict(rows, abstain_below=_ABSTAIN_BELOW)
        pred = results[0]

        if pred["abstained"]:
            return AnnotationResult(
                model_name=self.name,
                abstained=True,
                confidence=pred.get("overall_confidence", 0.0),
            )

        payload = clean_payload(pred.get("normalized_payload") or {})
        return AnnotationResult(
            model_name=self.name,
            disease=payload.get("disease"),
            population=payload.get("population") or [],
            topic=payload.get("topic") or [],
            outcome=payload.get("outcome") or [],
            study_type=payload.get("study_type") or [],
            review_type=payload.get("review_type") or [],
            other_diseases=payload.get("other_diseases") or [],
            num_studies=payload.get("num_studies"),
            num_participants=payload.get("num_participants"),
            date_of_last_lit=payload.get("date_of_last_lit"),
            confidence=pred.get("overall_confidence", 1.0),
            abstained=False,
        )

    def is_available(self) -> bool:
        return loader.is_loaded()

    def info(self) -> dict[str, Any]:
        info = loader.info()
        return {
            "name":                  self.name,
            "description":           self.description,
            "available":             self.is_available(),
            "backbone":              info.get(
                "backbone",
                "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
            ),
            "max_tokens":            512,
            "model_dir":             info.get("model_dir"),
            "version":               info.get("version"),
            "recommended_batch_size": 24,
        }


register(PubMedBERTModel())
