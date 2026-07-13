"""
model_registry.py
══════════════════
Pluggable annotation model registry.

How to add a new model
──────────────────────
1. Create  src/annotation_modeling/models/my_model.py
2. Write a class with:
     name:        str            ← unique identifier, e.g. "my_model"
     description: str
     def annotate(title, abstract, full_text) -> AnnotationResult
     def is_available() -> bool     ← False when checkpoint/weights not found
     def info()         -> dict     ← metadata shown by GET /models
3. End the file with:  register(MyModel())
4. Add one line to  src/annotation_modeling/models/__init__.py:
     from . import my_model  # noqa: F401

That's it — the model appears in GET /models and POST /annotate automatically.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


# ── Standardised output ───────────────────────────────────────────────────────

@dataclass
class AnnotationResult:
    """Common annotation output — every registered model returns this."""
    model_name:         str
    # Classification fields (public names — no revised_ prefix)
    disease:            str | None       = None
    population:         list[str]        = field(default_factory=list)
    topic:              list[str]        = field(default_factory=list)
    outcome:            list[str]        = field(default_factory=list)
    study_type:         list[str]        = field(default_factory=list)
    review_type:        list[str]        = field(default_factory=list)
    other_diseases:     list[str]        = field(default_factory=list)
    # Extraction slots
    num_studies:        str | None       = None
    num_participants:   str | None       = None
    date_of_last_lit:   str | None       = None
    extraction_methods: dict[str, str]   = field(default_factory=dict)
    extraction_confidence: dict[str, float] = field(default_factory=dict)
    extraction_evidence: dict[str, str]   = field(default_factory=dict)
    # AMSTAR2 methodological-quality output. This is intentionally separate
    # from classification labels so downstream systems do not treat AMSTAR2
    # as an annotation task.
    amstar2:            dict[str, Any] | None = None
    amstar2_overall_rating: str | None   = None
    # Quality signals
    confidence:         float            = 1.0
    abstained:          bool             = False


# ── Protocol every model must satisfy ────────────────────────────────────────

@runtime_checkable
class AnnotationModel(Protocol):
    name:        str
    description: str

    def annotate(
        self,
        title:     str,
        abstract:  str,
        full_text: str | None,
    ) -> AnnotationResult: ...

    def is_available(self) -> bool: ...
    def info(self)         -> dict[str, Any]: ...


# ── Registry ──────────────────────────────────────────────────────────────────

_registry: dict[str, AnnotationModel] = {}


def register(model: AnnotationModel) -> None:
    """Register a model. Call this at module level inside each model file."""
    if model.name in _registry:
        logger.warning("Model '%s' already registered — overwriting.", model.name)
    _registry[model.name] = model
    logger.debug("Registered annotation model: %s", model.name)


def get(name: str) -> AnnotationModel:
    """Return a registered model by name, or raise KeyError."""
    if name not in _registry:
        raise KeyError(
            f"Model '{name}' not registered. Available: {sorted(_registry)}"
        )
    return _registry[name]


def list_all() -> list[dict[str, Any]]:
    """Return info dicts for all registered models (for GET /models)."""
    return [m.info() for m in _registry.values()]


def available_names() -> list[str]:
    """Return names of models that are currently available (checkpoint exists / loaded)."""
    return [name for name, m in _registry.items() if m.is_available()]
