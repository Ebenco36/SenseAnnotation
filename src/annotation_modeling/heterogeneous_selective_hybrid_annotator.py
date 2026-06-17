from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from annotation_modeling.extraction import extract_structured_fields
from annotation_modeling.io_utils import load_jsonl, write_jsonl
from annotation_modeling.schema import EXTRACTION_TASK_NAMES
from annotation_modeling.selective_hybrid_semantic import load_model_bundle as load_semantic_bundle
from annotation_modeling.selective_hybrid_semantic import predict_rows as predict_semantic_rows
from annotation_modeling.selective_hybrid_semantic import train_selective_hybrid_semantic


def _extraction_confidence(task_name: str, value: str) -> float:
    if task_name == "date_of_last_lit":
        if len(value) == 10:
            return 0.82
        if len(value) == 7:
            return 0.74
        return 0.66
    if task_name == "num_participants":
        return 0.78
    if task_name == "num_studies":
        return 0.76
    return 0.7


def train_heterogeneous_selective_hybrid_annotator(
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
    output_root = Path(output_model_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    semantic_dir = output_root / "semantic_component"
    semantic_report = train_selective_hybrid_semantic(
        gold_dataset_path=gold_dataset_path,
        weak_dataset_path=weak_dataset_path,
        output_model_dir=semantic_dir,
        routed_tasks=routed_tasks,
        holdout_fraction=holdout_fraction,
        seed=seed,
        gold_repeats=gold_repeats,
        backbone=backbone,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_length=max_length,
        max_steps=max_steps,
        local_files_only=local_files_only,
        use_peft=use_peft,
        max_weak_to_gold_ratio=max_weak_to_gold_ratio,
        max_weak_examples_per_task=max_weak_examples_per_task,
        min_weak_task_confidence=min_weak_task_confidence,
    )
    semantic_bundle = load_semantic_bundle(semantic_dir)

    bundle = {
        "model_type": "heterogeneous_selective_hybrid_annotator_v1",
        "semantic_component_dir": str(semantic_dir),
        "backbone": backbone,
        "routed_tasks": list(semantic_bundle["routed_tasks"]),
        "extraction_component": {
            "component_type": "question_guided_extractor",
            "task_names": sorted(list(EXTRACTION_TASK_NAMES)),
        },
        "metrics": {
            "semantic": semantic_bundle["metrics"],
        },
    }
    with (output_root / "bundle.pkl").open("wb") as handle:
        pickle.dump(bundle, handle)
    return {
        "status": "success",
        "model_dir": str(output_root),
        "model_type": bundle["model_type"],
        "routed_tasks": bundle["routed_tasks"],
        "metrics": bundle["metrics"],
        "semantic_report": semantic_report,
    }


def load_model_bundle(model_dir: str | Path) -> dict[str, Any]:
    root = Path(model_dir)
    with (root / "bundle.pkl").open("rb") as handle:
        bundle = pickle.load(handle)
    bundle["semantic_bundle"] = load_semantic_bundle(bundle["semantic_component_dir"])
    return bundle


def predict_rows(model_bundle: dict[str, Any], candidate_rows: list[dict], abstain_below: float = 0.45) -> list[dict]:
    semantic_predictions = predict_semantic_rows(model_bundle["semantic_bundle"], candidate_rows, abstain_below=0.0)
    outputs = []
    for semantic_prediction, row in zip(semantic_predictions, candidate_rows):
        text = (row.get("input_text") or "").strip()
        normalized_payload = dict(semantic_prediction.get("normalized_payload") or {})
        labels = list(semantic_prediction.get("labels") or [])
        confidences = [float(item.get("label_confidence", 0.0)) for item in labels]
        task_outputs = list((semantic_prediction.get("raw_payload") or {}).get("task_outputs") or [])

        if text:
            extracted = extract_structured_fields(text)
            for task_name, value in extracted.items():
                if not value:
                    task_outputs.append(
                        {
                            "task_name": task_name,
                            "task_group": "structured_extraction",
                            "component": "extraction_component",
                            "status": "no_answer",
                            "value": None,
                            "confidence": 0.0,
                        }
                    )
                    continue
                confidence = _extraction_confidence(task_name, value)
                normalized_payload[task_name] = value
                labels.append(
                    {
                        "task_name": task_name,
                        "label_value": value,
                        "label_confidence": confidence,
                        "rank": 1,
                        "is_positive": True,
                    }
                )
                confidences.append(confidence)
                task_outputs.append(
                    {
                        "task_name": task_name,
                        "task_group": "structured_extraction",
                        "component": "extraction_component",
                        "status": "predicted",
                        "value": value,
                        "confidence": confidence,
                    }
                )

        overall_confidence = max(confidences) if confidences else 0.0
        should_abstain = overall_confidence < abstain_below or not labels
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
                    "predictor": "heterogeneous_selective_hybrid_annotator_v1",
                    "routed_tasks": model_bundle["routed_tasks"],
                    "task_outputs": task_outputs,
                },
                "normalized_payload": None if should_abstain else normalized_payload,
                "labels": [] if should_abstain else labels,
            }
        )
    return outputs


def predict_dataset(model_dir: str | Path, candidates_path: str | Path, output_path: str | Path, abstain_below: float = 0.45) -> dict[str, Any]:
    bundle = load_model_bundle(model_dir)
    candidates = load_jsonl(candidates_path)
    outputs = predict_rows(bundle, candidates, abstain_below=abstain_below)
    write_jsonl(output_path, outputs)
    abstained = sum(1 for row in outputs if row["abstained"])
    return {
        "status": "success",
        "model_dir": str(model_dir),
        "candidates_path": str(candidates_path),
        "output_path": str(output_path),
        "processed": len(outputs),
        "abstained": abstained,
    }
