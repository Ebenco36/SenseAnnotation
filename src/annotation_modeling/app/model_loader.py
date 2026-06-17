"""Singleton model loader — loads the PubMedBERT checkpoint once at startup."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any, Callable

logger = logging.getLogger(__name__)

# Ensure annotation_modeling src is on the path regardless of how the app is run
_SRC = Path(__file__).resolve().parents[2] / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))


class ModelLoader:
    """Holds the loaded model bundle in memory.

    Call ``load()`` once at application startup (via FastAPI lifespan).
    All subsequent ``predict()`` calls reuse the in-memory bundle.
    """

    def __init__(self) -> None:
        self._bundle: dict[str, Any] | None = None
        self._predict_fn: Callable | None   = None
        self._model_dir: str | None         = None
        self._backbone:  str | None         = None

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def load(self) -> None:
        model_dir = os.environ.get("ANNOTATION_MODEL_DIR", "").strip()
        if not model_dir:
            logger.warning(
                "ANNOTATION_MODEL_DIR env var not set — "
                "service will start but /predict will return 503 until a model is loaded."
            )
            return

        model_path = Path(model_dir)
        if not model_path.exists():
            logger.warning(
                "ANNOTATION_MODEL_DIR=%s does not exist — "
                "service will start but /predict will return 503.",
                model_dir,
            )
            return

        logger.info("Loading annotation model from %s …", model_dir)
        try:
            # Import lazily to avoid pulling in torch/transformers at import time
            from annotation_modeling.heterogeneous_finetuned_annotator import (  # noqa: PLC0415
                load_model_bundle,
                predict_rows,
            )
            self._bundle      = load_model_bundle(model_dir)
            self._predict_fn  = predict_rows
            self._model_dir   = model_dir
            self._backbone    = self._bundle.get("backbone", "unknown")
            logger.info("Model loaded — backbone: %s", self._backbone)
        except Exception:
            logger.exception("Failed to load model from %s", model_dir)

    def unload(self) -> None:
        self._bundle     = None
        self._predict_fn = None

    # ── Status ────────────────────────────────────────────────────────────────

    def is_loaded(self) -> bool:
        return self._bundle is not None

    def info(self) -> dict:
        if not self.is_loaded():
            return {"loaded": False}
        # Read version from manifest if present
        version: str | None = None
        if self._model_dir:
            manifest_path = Path(self._model_dir) / "manifest.json"
            if manifest_path.exists():
                import json
                try:
                    manifest = json.loads(manifest_path.read_text())
                    version = manifest.get("version") or manifest.get("training_timestamp")
                except Exception:
                    pass
        return {
            "loaded":    True,
            "model_dir": self._model_dir,
            "backbone":  self._backbone,
            "version":   version,
        }

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, rows: list[dict], abstain_below: float = 0.45) -> list[dict]:
        if not self.is_loaded():
            raise RuntimeError("Model is not loaded — set ANNOTATION_MODEL_DIR env var.")
        assert self._predict_fn is not None
        return self._predict_fn(self._bundle, rows, abstain_below=abstain_below)


# Module-level singleton — imported by main.py
loader = ModelLoader()
