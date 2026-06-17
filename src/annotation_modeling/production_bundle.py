from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from annotation_modeling.heterogeneous_finetuned_annotator import (
    train_heterogeneous_finetuned_annotator,
)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _relative_artifact_path(output_root: Path, artifact_path: Path) -> str:
    try:
        return str(artifact_path.relative_to(output_root))
    except ValueError:
        return str(artifact_path)


def build_production_model_bundle(
    *,
    gold_dataset_path: str | Path,
    weak_dataset_path: str | Path,
    output_dir: str | Path,
    holdout_fraction: float = 0.25,
    seed: int = 42,
    gold_repeats: int = 5,
    backbone: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    epochs: int = 3,
    batch_size: int = 16,
    gradient_accumulation_steps: int = 2,
    learning_rate: float = 2e-5,
    max_length: int = 512,
    max_steps: int | None = None,
    local_files_only: bool = True,
    use_peft: bool = True,
    max_weak_to_gold_ratio: float | None = None,
    max_weak_examples_per_task: int | None = None,
    min_weak_task_confidence: float | None = None,
    tasks: list[str] | None = None,
) -> dict[str, Any]:
    """Train and package the production annotation model.

    Trains a single heterogeneous_finetuned_annotator (PubMedBERT + LoRA) with:
      - Random window sampling during training (full-text coverage via augmentation)
      - Sliding window inference (full-text coverage at prediction time)
      - Hybrid regex+QA extraction for num_studies, num_participants, date_of_last_lit
    """
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    model_dir = output_root / "finetuned_annotator"

    training_report = train_heterogeneous_finetuned_annotator(
        gold_dataset_path=gold_dataset_path,
        output_model_dir=model_dir,
        backbone=backbone,
        weak_dataset_path=weak_dataset_path,
        holdout_fraction=holdout_fraction,
        seed=seed,
        gold_repeats=gold_repeats,
        epochs=epochs,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        max_length=max_length,
        max_steps=max_steps,
        local_files_only=local_files_only,
        use_peft=use_peft,
        max_weak_to_gold_ratio=max_weak_to_gold_ratio,
        max_weak_examples_per_task=max_weak_examples_per_task,
        min_weak_task_confidence=min_weak_task_confidence,
        tasks=tasks,
    )

    manifest = {
        "status": "success",
        "bundle_type": "annotation_production_bundle_v2",
        "gold_dataset_path": str(gold_dataset_path),
        "weak_dataset_path": str(weak_dataset_path),
        "model_dir": _relative_artifact_path(output_root, model_dir),
        "training_config": {
            "backbone": backbone,
            "holdout_fraction": holdout_fraction,
            "seed": seed,
            "gold_repeats": gold_repeats,
            "epochs": epochs,
            "batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "effective_batch_size": batch_size * gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "max_steps": max_steps,
            "local_files_only": local_files_only,
            "use_peft": use_peft,
            "max_weak_to_gold_ratio": max_weak_to_gold_ratio,
            "max_weak_examples_per_task": max_weak_examples_per_task,
            "min_weak_task_confidence": min_weak_task_confidence,
            "tasks": tasks,
        },
        "reports": {
            "training": training_report,
        },
    }
    _write_json(output_root / "production_bundle_manifest.json", manifest)
    return manifest
