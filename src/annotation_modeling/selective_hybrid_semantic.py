from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

from annotation_modeling.fine_tuned_semantic import (
    SEMANTIC_TASK_NAMES,
    load_model_bundle as load_fine_tuned_bundle,
)
from annotation_modeling.fine_tuned_semantic import predict_rows as predict_fine_tuned_rows
from annotation_modeling.fine_tuned_semantic import train_finetuned_semantic
from annotation_modeling.ogmra_ws_model import load_model_bundle as load_ogmra_bundle
from annotation_modeling.ogmra_ws_model import predict_rows as predict_ogmra_rows
from annotation_modeling.ogmra_ws_model import train_ogmra_ws
from annotation_modeling.ontology import project_prediction_payload
from annotation_modeling.schema import EXTRACTION_TASK_NAMES


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _filter_labels_for_task(labels: list[dict[str, Any]], task_name: str) -> list[dict[str, Any]]:
    return [dict(item) for item in labels if item.get("task_name") == task_name]


def _remove_task_from_labels(labels: list[dict[str, Any]], task_name: str) -> list[dict[str, Any]]:
    return [dict(item) for item in labels if item.get("task_name") != task_name]


def _remove_task_from_payload(payload: dict[str, Any], task_name: str) -> dict[str, Any]:
    return {key: value for key, value in payload.items() if key != task_name}


def _remove_extraction_tasks(payload: dict[str, Any], labels: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    semantic_payload = {key: value for key, value in payload.items() if key not in EXTRACTION_TASK_NAMES}
    semantic_labels = [dict(item) for item in labels if item.get("task_name") not in EXTRACTION_TASK_NAMES]
    return semantic_payload, semantic_labels


def _compose_metrics(
    ogmra_metrics: dict[str, dict[str, Any]],
    fine_tuned_metrics: dict[str, dict[str, Any]],
    routed_tasks: set[str],
) -> dict[str, dict[str, Any]]:
    metrics = {task_name: dict(task_metrics) for task_name, task_metrics in ogmra_metrics.items()}
    for task_name in routed_tasks:
        if task_name in fine_tuned_metrics:
            metrics[task_name] = dict(fine_tuned_metrics[task_name])
            metrics[task_name]["selected_component"] = "fine_tuned"
        elif task_name in metrics:
            metrics[task_name]["selected_component"] = "ogmra_ws_fallback"
    for task_name, task_metrics in metrics.items():
        task_metrics.setdefault("selected_component", "ogmra_ws")
    return metrics


def train_selective_hybrid_semantic(
    gold_dataset_path: str | Path,
    weak_dataset_path: str | Path,
    output_model_dir: str | Path,
    *,
    routed_tasks: list[str] | None = None,
    holdout_fraction: float = 0.25,
    seed: int = 42,
    gold_repeats: int = 5,
    backbone: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    epochs: int = 2,
    batch_size: int = 4,
    learning_rate: float = 2e-5,
    max_length: int = 384,
    max_steps: int | None = None,
    local_files_only: bool = True,
    use_peft: bool = True,
    max_weak_to_gold_ratio: float | None = None,
    max_weak_examples_per_task: int | None = None,
    min_weak_task_confidence: float | None = None,
) -> dict[str, Any]:
    selected_routed_tasks = sorted({task for task in (routed_tasks or ["revised_outcome"]) if task in SEMANTIC_TASK_NAMES})
    if not selected_routed_tasks:
        raise ValueError("Selective hybrid semantic training requires at least one routed semantic task.")

    output_root = Path(output_model_dir)
    output_root.mkdir(parents=True, exist_ok=True)

    ogmra_path = output_root / "ogmra_ws.pkl"
    ogmra_report = train_ogmra_ws(
        gold_dataset_path=gold_dataset_path,
        weak_dataset_path=weak_dataset_path,
        output_model_path=ogmra_path,
        holdout_fraction=holdout_fraction,
        seed=seed,
        gold_repeats=gold_repeats,
    )

    fine_tuned_dir = output_root / "fine_tuned_component"
    fine_tuned_report = train_finetuned_semantic(
        gold_dataset_path=gold_dataset_path,
        weak_dataset_path=weak_dataset_path,
        output_model_dir=fine_tuned_dir,
        backbone=backbone,
        holdout_fraction=holdout_fraction,
        seed=seed,
        gold_repeats=gold_repeats,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_length=max_length,
        max_steps=max_steps,
        local_files_only=local_files_only,
        tasks=selected_routed_tasks,
        use_peft=use_peft,
        max_weak_to_gold_ratio=max_weak_to_gold_ratio,
        max_weak_examples_per_task=max_weak_examples_per_task,
        min_weak_task_confidence=min_weak_task_confidence,
    )

    manifest = {
        "model_type": "selective_hybrid_semantic_v1",
        "gold_dataset_path": str(gold_dataset_path),
        "weak_dataset_path": str(weak_dataset_path),
        "routed_tasks": selected_routed_tasks,
        "ogmra_model_path": str(ogmra_path.resolve()),
        "fine_tuned_model_dir": str(fine_tuned_dir.resolve()),
        "metrics": _compose_metrics(ogmra_report["metrics"], fine_tuned_report["metrics"], set(selected_routed_tasks)),
        "training_config": {
            "holdout_fraction": holdout_fraction,
            "seed": seed,
            "gold_repeats": gold_repeats,
            "backbone": backbone,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "max_steps": max_steps,
            "local_files_only": local_files_only,
            "use_peft": use_peft,
            "max_weak_to_gold_ratio": max_weak_to_gold_ratio,
            "max_weak_examples_per_task": max_weak_examples_per_task,
            "min_weak_task_confidence": min_weak_task_confidence,
        },
    }
    _save_json(output_root / "manifest.json", manifest)
    return {
        "status": "success",
        "model_dir": str(output_root),
        "model_type": manifest["model_type"],
        "routed_tasks": selected_routed_tasks,
        "metrics": manifest["metrics"],
        "ogmra_report": ogmra_report,
        "fine_tuned_report": fine_tuned_report,
    }


def load_model_bundle(model_dir: str | Path) -> dict[str, Any]:
    model_root = Path(model_dir)
    manifest = json.loads((model_root / "manifest.json").read_text(encoding="utf-8"))
    manifest["ogmra_bundle"] = load_ogmra_bundle(manifest["ogmra_model_path"])
    manifest["fine_tuned_bundle"] = load_fine_tuned_bundle(manifest["fine_tuned_model_dir"])
    return manifest


def predict_rows(model_bundle: dict[str, Any], candidate_rows: list[dict], abstain_below: float = 0.45) -> list[dict]:
    routed_tasks = set(model_bundle["routed_tasks"])
    ogmra_predictions = predict_ogmra_rows(model_bundle["ogmra_bundle"], candidate_rows, abstain_below=abstain_below)
    fine_tuned_predictions = predict_fine_tuned_rows(model_bundle["fine_tuned_bundle"], candidate_rows)
    outputs = []

    for ogmra_prediction, fine_tuned_prediction, row in zip(ogmra_predictions, fine_tuned_predictions, candidate_rows):
        ogmra_payload, ogmra_labels = _remove_extraction_tasks(
            dict(ogmra_prediction.get("normalized_payload") or {}),
            list(ogmra_prediction.get("labels") or []),
        )
        merged_payload = dict(ogmra_payload)
        merged_labels = list(ogmra_labels)
        task_outputs = []

        for task_name in sorted(SEMANTIC_TASK_NAMES):
            ogmra_task_labels = _filter_labels_for_task(ogmra_labels, task_name)
            fine_tuned_task_labels = _filter_labels_for_task(list(fine_tuned_prediction.get("labels") or []), task_name)

            if task_name in routed_tasks and fine_tuned_task_labels:
                merged_labels = _remove_task_from_labels(merged_labels, task_name)
                merged_payload = _remove_task_from_payload(merged_payload, task_name)
                merged_labels.extend(fine_tuned_task_labels)
                if task_name in (fine_tuned_prediction.get("normalized_payload") or {}):
                    merged_payload[task_name] = (fine_tuned_prediction.get("normalized_payload") or {})[task_name]
                task_outputs.append(
                    {
                        "task_name": task_name,
                        "selected_component": "fine_tuned",
                        "fallback_available": bool(ogmra_task_labels),
                        "label_count": len(fine_tuned_task_labels),
                    }
                )
                continue

            if task_name in routed_tasks:
                task_outputs.append(
                    {
                        "task_name": task_name,
                        "selected_component": "ogmra_ws_fallback",
                        "fallback_available": bool(ogmra_task_labels),
                        "label_count": len(ogmra_task_labels),
                    }
                )
                continue

            task_outputs.append(
                {
                    "task_name": task_name,
                    "selected_component": "ogmra_ws",
                    "fallback_available": False,
                    "label_count": len(ogmra_task_labels),
                }
            )

        merged_payload = project_prediction_payload(merged_payload)
        confidences = [float(item.get("label_confidence", 0.0)) for item in merged_labels]
        overall_confidence = max(confidences) if confidences else 0.0
        should_abstain = overall_confidence < abstain_below or not merged_labels

        outputs.append(
            {
                "primary_id": row["primary_id"],
                "doi": row.get("doi"),
                "title": row.get("title"),
                "abstract": row.get("abstract"),
                "journal": row.get("journal"),
                "year": row.get("year"),
                "source": row.get("source"),
                "prediction_status": "abstained" if should_abstain else "predicted",
                "overall_confidence": float(overall_confidence),
                "abstained": bool(should_abstain),
                "raw_payload": {
                    "predictor": "selective_hybrid_semantic_v1",
                    "routed_tasks": sorted(routed_tasks),
                    "task_outputs": task_outputs,
                },
                "normalized_payload": None if should_abstain else merged_payload,
                "labels": [] if should_abstain else merged_labels,
            }
        )
    return outputs
