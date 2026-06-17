"""
model_config_store.py
─────────────────────
Persist model configurations (remote URL, backbone, etc.) to a JSON file.

The config file path defaults to $SENSE_MODEL_CONFIG_PATH
(or ~/.cache/sense-annotation/models_config.json if unset).

Each entry shape:
  {
    "name":         "vaxscope",          # registry key
    "display_name": "VaxScope",
    "description":  "...",
    "backbone":     "yikuan8/Clinical-Longformer",
    "max_tokens":   2048,
    "checkpoint_url": "hf://org/repo/file.pt",
    "sha256":       null,                # optional integrity check
    "enabled":      true
  }
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_DEFAULT_CONFIG_PATH = Path(
    os.environ.get(
        "SENSE_MODEL_CONFIG_PATH",
        str(Path.home() / ".cache" / "sense-annotation" / "models_config.json"),
    )
)

_lock = threading.Lock()


@dataclass
class ModelConfig:
    name: str
    display_name: str
    description: str
    backbone: str
    max_tokens: int
    checkpoint_url: str
    sha256: str | None = None
    enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ModelConfig":
        return cls(
            name=d["name"],
            display_name=d.get("display_name", d["name"]),
            description=d.get("description", ""),
            backbone=d.get("backbone", ""),
            max_tokens=int(d.get("max_tokens", 512)),
            checkpoint_url=d.get("checkpoint_url", ""),
            sha256=d.get("sha256"),
            enabled=bool(d.get("enabled", True)),
        )


def _config_path() -> Path:
    return Path(os.environ.get("SENSE_MODEL_CONFIG_PATH", str(_DEFAULT_CONFIG_PATH)))


def _load_raw() -> list[dict]:
    p = _config_path()
    if not p.exists():
        return []
    try:
        with open(p) as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def _save_raw(configs: list[dict]) -> None:
    p = _config_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w") as fh:
        json.dump(configs, fh, indent=2)
    tmp.replace(p)


# ── Public API ─────────────────────────────────────────────────────────────────

def list_configs() -> list[ModelConfig]:
    with _lock:
        return [ModelConfig.from_dict(d) for d in _load_raw()]


def get_config(name: str) -> ModelConfig | None:
    with _lock:
        for d in _load_raw():
            if d.get("name") == name:
                return ModelConfig.from_dict(d)
    return None


def upsert_config(cfg: ModelConfig) -> None:
    with _lock:
        rows = _load_raw()
        for i, d in enumerate(rows):
            if d.get("name") == cfg.name:
                rows[i] = cfg.to_dict()
                _save_raw(rows)
                return
        rows.append(cfg.to_dict())
        _save_raw(rows)


def delete_config(name: str) -> bool:
    with _lock:
        rows = _load_raw()
        new = [d for d in rows if d.get("name") != name]
        if len(new) == len(rows):
            return False
        _save_raw(new)
        return True


def seed_defaults() -> None:
    """Write built-in model configs if the store is empty."""
    if list_configs():
        return
    defaults = [
        ModelConfig(
            name="vaxscope",
            display_name="VaxScope",
            description="Clinical-Longformer (2048 tokens) fine-tuned on vaccine-related systematic reviews. Classifies disease, topic, study type, outcome, population, and review type.",
            backbone="yikuan8/Clinical-Longformer",
            max_tokens=2048,
            checkpoint_url=os.environ.get(
                "VAXSCOPE_CHECKPOINT",
                "hf://ebenco94/vaxscope-checkpoint/vaxscope_pubmedbert_v1.pt",
            ),
            sha256=None,
            enabled=True,
        ),
        ModelConfig(
            name="pubmedbert",
            display_name="PubMedBERT",
            description="PubMedBERT fine-tuned annotator for Sense evidence synthesis pipeline. Requires a local model directory.",
            backbone="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
            max_tokens=512,
            checkpoint_url=os.environ.get("ANNOTATION_MODEL_DIR", ""),
            sha256=None,
            enabled=bool(os.environ.get("ANNOTATION_MODEL_DIR", "")),
        ),
    ]
    for d in defaults:
        upsert_config(d)
