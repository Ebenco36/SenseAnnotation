"""
VaxScope Clinical-Longformer — registered as 'vaxscope'.

Checkpoint loaded lazily on first request (CPU only — MPS causes shader hang).
"""
from __future__ import annotations

import os
from typing import Any

from annotation_modeling.model_registry import AnnotationResult, register
from annotation_modeling.vaxscope_adapter import _DEFAULT_CHECKPOINT
from annotation_modeling.vaxscope_adapter import annotate as _run


class VaxScopeModel:
    name = "vaxscope"
    description = (
        "VaxScope: Clinical-Longformer (2048 tokens) trained on vaccine and "
        "infectious-disease systematic reviews. Strongest on infectious disease and "
        "vaccine-efficacy literature."
    )

    def annotate(self, title: str, abstract: str, full_text: str | None) -> AnnotationResult:
        ann = _run(title=title, abstract=abstract, full_text=full_text)
        return AnnotationResult(
            model_name=self.name,
            disease=ann.disease,
            # vaxscope_adapter returns revised_* names; strip prefix for registry contract
            population=ann.revised_population,
            topic=ann.revised_topic,
            outcome=ann.revised_outcome,
            study_type=ann.revised_study_type,
            review_type=ann.revised_review_type,
            other_diseases=[],
            num_studies=ann.num_studies,
            num_participants=ann.num_participants,
            date_of_last_lit=ann.date_of_last_lit,
            extraction_methods=ann.extraction_methods,
            extraction_confidence=ann.extraction_confidence,
            extraction_evidence=ann.extraction_evidence,
            amstar2=ann.amstar2,
            amstar2_overall_rating=ann.amstar2_overall_rating,
        )

    def is_available(self) -> bool:
        if os.path.exists(_DEFAULT_CHECKPOINT):
            return True
        from annotation_modeling.model_config_store import get_config
        cfg = get_config("vaxscope")
        return cfg is not None and bool(cfg.checkpoint_url)

    def info(self) -> dict[str, Any]:
        return {
            "name":                  self.name,
            "description":           self.description,
            "available":             self.is_available(),
            "backbone":              "yikuan8/Clinical-Longformer",
            "max_tokens":            2048,
            "checkpoint":            str(_DEFAULT_CHECKPOINT),
            "recommended_batch_size": 8,
        }


register(VaxScopeModel())
