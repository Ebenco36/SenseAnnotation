"""
vaxscope_adapter.py
════════════════════
Loads the VaxScope checkpoint (Clinical-Longformer multi-head classifier) and
exposes a clean annotation function that maps VaxScope field names to the
SenseAnnotation schema.

VaxScope → SenseAnnotation field mapping:
  disease      → disease            (unchanged)
  topic        → revised_topic
  study_type   → revised_study_type
  review_type  → revised_review_type
  population   → revised_population
  outcome      → revised_outcome

Numeric/date extraction (num_studies, num_participants, date_of_last_lit)
is handled by our own hybrid_extractor, which gives higher accuracy than
VaxScope's built-in QA (calibrated arbitration, context windowing, ≥0.20 threshold).

When full_text is supplied (the section-sliced, reference-free methods+results
excerpt — see SenseBackend's full_text_override), classification additively
appends it to the title+abstract input rather than replacing it. The checkpoint
was calibrated on title+abstract alone; this hasn't been validated as helpful
yet — that's what the abstract-vs-full-text comparison framework is for.

Device note:
  Clinical-Longformer's global attention causes a multi-hour shader compilation
  hang on Apple Silicon MPS for both training and inference. VaxScope always runs
  on CPU.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from annotation_modeling.amstar2 import assess_amstar2
from annotation_modeling.hybrid_extractor import hybrid_extract_all

logger = logging.getLogger(__name__)

# ── Defaults ──────────────────────────────────────────────────────────────────

_DEFAULT_CHECKPOINT = os.environ.get(
    "VAXSCOPE_CHECKPOINT",
    "/Users/awotoroebenezer/Desktop/vaxscope-inference/vaxscope_pubmedbert_v1.pt",
)

_SINGLELABEL_FIELDS = ["disease"]
_MULTILABEL_FIELDS = ["topic", "study_type", "review_type", "population", "outcome"]
_THRESHOLD = 0.5

_FIELD_MAP: dict[str, str] = {
    "topic":        "revised_topic",
    "study_type":   "revised_study_type",
    "review_type":  "revised_review_type",
    "population":   "revised_population",
    "outcome":      "revised_outcome",
}


# ── Model ─────────────────────────────────────────────────────────────────────

class _VaxScopeClassifier(nn.Module):
    def __init__(self, model_name: str, labels: dict[str, list[str]]) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(0.1)
        self.heads = nn.ModuleDict({
            field: nn.Linear(hidden, len(space))
            for field, space in labels.items()
        })
        self._is_longformer = "longformer" in model_name.lower()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if self._is_longformer:
            global_attention_mask = torch.zeros_like(input_ids)
            global_attention_mask[:, 0] = 1
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                global_attention_mask=global_attention_mask,
            )
        else:
            outputs = self.encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
        cls = self.dropout(outputs.last_hidden_state[:, 0])
        return {field: head(cls) for field, head in self.heads.items()}


# ── Singleton ─────────────────────────────────────────────────────────────────

@dataclass
class _VaxScopeState:
    model: _VaxScopeClassifier
    tokenizer: Any
    labels: dict[str, list[str]]
    max_len: int


@lru_cache(maxsize=1)
def _load_state(checkpoint_path: str) -> _VaxScopeState:
    logger.info("Loading VaxScope checkpoint from %s …", checkpoint_path)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    model_name: str = ckpt["model_name"]
    max_len: int = ckpt["max_len"]
    labels: dict[str, list[str]] = ckpt["labels"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = _VaxScopeClassifier(model_name, labels)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    logger.info("VaxScope ready — backbone=%s max_len=%d", model_name, max_len)
    return _VaxScopeState(model=model, tokenizer=tokenizer, labels=labels, max_len=max_len)


def _get_state() -> _VaxScopeState:
    checkpoint_path = _DEFAULT_CHECKPOINT
    if not os.path.exists(checkpoint_path):
        from annotation_modeling.checkpoint_manager import pull
        from annotation_modeling.model_config_store import get_config
        cfg = get_config("vaxscope")
        if cfg is None or not cfg.checkpoint_url:
            raise FileNotFoundError(
                f"VaxScope checkpoint not found at {checkpoint_path!r} and no "
                "remote URL is configured in the model registry for 'vaxscope'."
            )
        logger.info(
            "Local path %r not found — pulling checkpoint from %s …",
            checkpoint_path,
            cfg.checkpoint_url,
        )
        checkpoint_path = str(pull("vaxscope", cfg.checkpoint_url, sha256=cfg.sha256))
    return _load_state(checkpoint_path)


# ── Classification helpers ─────────────────────────────────────────────────────

def _predict_labels(state: _VaxScopeState, text: str) -> dict[str, Any]:
    enc = state.tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=state.max_len,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = state.model(enc["input_ids"], enc["attention_mask"])

    result: dict[str, Any] = {}
    for field in _SINGLELABEL_FIELDS:
        idx = torch.argmax(outputs[field], dim=1).item()
        result[field] = state.labels[field][idx]
    for field in _MULTILABEL_FIELDS:
        probs = torch.sigmoid(outputs[field])[0]
        result[field] = [
            state.labels[field][i]
            for i, p in enumerate(probs)
            if p.item() > _THRESHOLD
        ]
    return result


def _postprocess(pred: dict[str, Any]) -> dict[str, Any]:
    # VaxScope rule: outcome only makes sense for efficacy papers
    if "efficacy_effectiveness" not in pred.get("topic", []):
        pred["outcome"] = []

    pred["study_type"] = [s.replace("-", "_") for s in pred.get("study_type", [])]

    populations = pred.get("population", [])
    if not populations:
        pred["population"] = ["all_age_groups"]
    elif all(g in populations for g in ("children", "adolescents", "adults", "elderly")):
        pred["population"] = ["all_age_groups"]

    return pred


def _remap_fields(pred: dict[str, Any]) -> dict[str, Any]:
    return {_FIELD_MAP.get(k, k): v for k, v in pred.items()}


# ── Public API ────────────────────────────────────────────────────────────────

@dataclass
class VaxScopeAnnotation:
    disease: str
    revised_topic: list[str]
    revised_study_type: list[str]
    revised_review_type: list[str]
    revised_population: list[str]
    revised_outcome: list[str]
    num_studies: str | None
    num_participants: str | None
    date_of_last_lit: str | None
    extraction_methods: dict[str, str]
    extraction_confidence: dict[str, float]
    extraction_evidence: dict[str, str]
    amstar2: dict[str, Any] | None
    amstar2_overall_rating: str | None


def annotate(
    title: str,
    abstract: str,
    full_text: str | None = None,
) -> VaxScopeAnnotation:
    """Run the full VaxScope annotation pipeline on a single paper.

    Classification (disease / topic / study_type / review_type / population / outcome)
    uses title + abstract fed to the Clinical-Longformer checkpoint on CPU.

    Extraction (num_studies / num_participants / date_of_last_lit) uses our
    hybrid regex+QA extractor on full_text (or title+abstract as fallback).
    """
    state = _get_state()

    # Additive, not replacing: title+abstract is always present (what the
    # checkpoint was calibrated on). When full_text is supplied — the
    # section-sliced, reference-free methods+results excerpt SenseBackend
    # sends via full_text_override, already capped to a few thousand chars —
    # it's appended as extra context rather than swapped in, so this never
    # makes classification input shorter or less informative than the
    # abstract-only baseline.
    classification_text = f"{title.strip()}\n{abstract.strip()}"
    if full_text:
        classification_text = f"{classification_text}\n{full_text.strip()}"
    labels = _predict_labels(state, classification_text)
    labels = _postprocess(labels)
    labels = _remap_fields(labels)

    extraction_text = (full_text or f"{title}\n{abstract}").strip()
    # qa_mode="fallback": the QA model only runs for fields where regex came
    # back empty or low-confidence, keeping the common case fast.
    extraction_results = hybrid_extract_all(extraction_text, use_qa=True, qa_mode="fallback")

    methods: dict[str, str] = {}
    confidences: dict[str, float] = {}
    evidences: dict[str, str] = {}
    extracted: dict[str, str | None] = {}
    for field_name, result in extraction_results.items():
        extracted[field_name] = result.value
        methods[field_name] = result.method
        confidences[field_name] = result.confidence
        evidences[field_name] = result.evidence
    amstar2_assessment = assess_amstar2(title=title, abstract=abstract, full_text=full_text)
    amstar2_payload = amstar2_assessment.to_payload()

    return VaxScopeAnnotation(
        disease=labels.get("disease", ""),
        revised_topic=labels.get("revised_topic", []),
        revised_study_type=labels.get("revised_study_type", []),
        revised_review_type=labels.get("revised_review_type", []),
        revised_population=labels.get("revised_population", []),
        revised_outcome=labels.get("revised_outcome", []),
        num_studies=extracted.get("num_studies"),
        num_participants=extracted.get("num_participants"),
        date_of_last_lit=extracted.get("date_of_last_lit"),
        extraction_methods=methods,
        extraction_confidence=confidences,
        extraction_evidence=evidences,
        amstar2=amstar2_payload,
        amstar2_overall_rating=amstar2_payload["overall_rating"],
    )
