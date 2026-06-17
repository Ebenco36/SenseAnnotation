"""
config_routes.py
────────────────
Admin API for managing model configs and triggering checkpoint downloads.

Routes:
  GET    /models/config              list all model configs
  POST   /models/config              create or update a model config
  GET    /models/config/{name}       get a single config
  PUT    /models/config/{name}       update a single config
  DELETE /models/config/{name}       delete a config

  POST   /models/{name}/pull         trigger async checkpoint download
  GET    /models/{name}/pull/status  get download progress
  DELETE /models/{name}/cache        evict cached checkpoint
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, HttpUrl

from annotation_modeling.checkpoint_manager import (
    evict,
    get_progress,
    is_cached,
    local_path,
    pull_async,
)
from annotation_modeling.model_config_store import (
    ModelConfig,
    delete_config,
    get_config,
    list_configs,
    upsert_config,
)

router = APIRouter(tags=["model-config"])


# ── Request / response schemas ─────────────────────────────────────────────────

class ModelConfigIn(BaseModel):
    name: str
    display_name: str
    description: str = ""
    backbone: str
    max_tokens: int = 512
    checkpoint_url: str
    sha256: str | None = None
    enabled: bool = True


class ModelConfigOut(BaseModel):
    name: str
    display_name: str
    description: str
    backbone: str
    max_tokens: int
    checkpoint_url: str
    sha256: str | None
    enabled: bool
    cached: bool


def _enrich(cfg: ModelConfig) -> dict[str, Any]:
    d = cfg.to_dict()
    d["cached"] = is_cached(cfg.name, cfg.checkpoint_url, cfg.sha256) if cfg.checkpoint_url else False
    return d


# ── Config CRUD ────────────────────────────────────────────────────────────────

@router.get("/models/config", response_model=list[ModelConfigOut])
def list_model_configs():
    return [_enrich(c) for c in list_configs()]


@router.post("/models/config", response_model=ModelConfigOut, status_code=201)
def create_model_config(body: ModelConfigIn):
    cfg = ModelConfig(**body.model_dump())
    upsert_config(cfg)
    return _enrich(cfg)


@router.get("/models/config/{name}", response_model=ModelConfigOut)
def get_model_config(name: str):
    cfg = get_config(name)
    if not cfg:
        raise HTTPException(status_code=404, detail=f"No config for model '{name}'")
    return _enrich(cfg)


@router.put("/models/config/{name}", response_model=ModelConfigOut)
def update_model_config(name: str, body: ModelConfigIn):
    if body.name != name:
        raise HTTPException(status_code=422, detail="name in body must match URL")
    cfg = ModelConfig(**body.model_dump())
    upsert_config(cfg)
    return _enrich(cfg)


@router.delete("/models/config/{name}", status_code=204)
def delete_model_config(name: str):
    if not delete_config(name):
        raise HTTPException(status_code=404, detail=f"No config for model '{name}'")


# ── Checkpoint pull ────────────────────────────────────────────────────────────

@router.post("/models/{name}/pull", status_code=202)
def pull_checkpoint(name: str):
    """Trigger a background download of this model's checkpoint."""
    cfg = get_config(name)
    if not cfg:
        raise HTTPException(status_code=404, detail=f"No config for model '{name}'")
    if not cfg.checkpoint_url:
        raise HTTPException(status_code=422, detail=f"Model '{name}' has no checkpoint_url configured")
    if is_cached(name, cfg.checkpoint_url, cfg.sha256):
        return {"status": "already_cached", "model_name": name}
    pull_async(name, cfg.checkpoint_url, cfg.sha256)
    return {"status": "downloading", "model_name": name}


@router.get("/models/{name}/pull/status")
def pull_status(name: str):
    """Return the current download progress for this model."""
    cfg = get_config(name)
    if not cfg:
        raise HTTPException(status_code=404, detail=f"No config for model '{name}'")
    progress = get_progress(name)
    # If no active download but file exists, report ready
    if progress.status == "idle" and cfg.checkpoint_url and is_cached(name, cfg.checkpoint_url, cfg.sha256):
        return {
            **progress.to_dict(),
            "status": "ready",
            "local_path": str(local_path(name, cfg.checkpoint_url)),
        }
    return progress.to_dict()


@router.delete("/models/{name}/cache", status_code=200)
def evict_checkpoint(name: str):
    """Delete the locally cached checkpoint file."""
    cfg = get_config(name)
    if not cfg:
        raise HTTPException(status_code=404, detail=f"No config for model '{name}'")
    deleted = evict(name, cfg.checkpoint_url)
    return {"evicted": deleted, "model_name": name}
