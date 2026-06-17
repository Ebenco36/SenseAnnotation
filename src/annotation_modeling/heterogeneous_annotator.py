from __future__ import annotations

import pickle
import tempfile
from pathlib import Path
from typing import Any

from annotation_modeling.extraction import extract_structured_fields
from annotation_modeling.io_utils import load_jsonl, write_jsonl
from annotation_modeling.ogmra_ws_model import (
    MULTILABEL_TASKS,
    OGMRATaskArtifact,
    load_model_bundle as load_ogmra_bundle,
    train_ogmra_ws,
)
from annotation_modeling.ontology import project_prediction_payload
from annotation_modeling.schema import (
    AUXILIARY_TASK_NAMES,
    EXTRACTION_TASK_NAMES,
    PRIMARY_SEMANTIC_TASK_NAMES,
    TASK_GROUPS,
)


def _task_group(task_name: str) -> str:
    if task_name in PRIMARY_SEMANTIC_TASK_NAMES:
        return "semantic_primary"
    if task_name in AUXILIARY_TASK_NAMES:
        return "semantic_auxiliary"
    if task_name in EXTRACTION_TASK_NAMES:
        return "structured_extraction"
    return "unknown"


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


def _group_metrics(metrics: dict[str, dict[str, Any]]) -> dict[str, dict[str, dict[str, Any]]]:
    grouped = {group_name: {} for group_name in TASK_GROUPS}
    for task_name, task_metrics in metrics.items():
        grouped.setdefault(_task_group(task_name), {})[task_name] = task_metrics
    return grouped


def train_heterogeneous_annotator(
    gold_dataset_path: str | Path,
    weak_dataset_path: str | Path,
    output_model_path: str | Path,
    holdout_fraction: float = 0.25,
    seed: int = 42,
    gold_repeats: int = 5,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        semantic_model_path = Path(tmpdir) / "semantic_ogmra_ws.pkl"
        semantic_report = train_ogmra_ws(
            gold_dataset_path=gold_dataset_path,
            weak_dataset_path=weak_dataset_path,
            output_model_path=semantic_model_path,
            holdout_fraction=holdout_fraction,
            seed=seed,
            gold_repeats=gold_repeats,
        )
        semantic_bundle = load_ogmra_bundle(semantic_model_path)

    bundle = {
        "model_type": "heterogeneous_review_annotator_v1",
        "gold_dataset_path": str(gold_dataset_path),
        "weak_dataset_path": str(weak_dataset_path),
        "task_groups": {key: sorted(value) for key, value in TASK_GROUPS.items()},
        "semantic_component": {
            "component_type": "ogmra_ws_semantic",
            "bundle": semantic_bundle,
            "task_names": sorted(list(semantic_bundle["tasks"].keys())),
        },
        "extraction_component": {
            "component_type": "question_guided_extractor",
            "task_names": sorted(list(EXTRACTION_TASK_NAMES)),
        },
        "metrics": {
            "by_task": semantic_report["metrics"],
            "by_group": _group_metrics(semantic_report["metrics"]),
        },
        "training_config": {
            "holdout_fraction": holdout_fraction,
            "seed": seed,
            "gold_repeats": gold_repeats,
        },
    }

    output = Path(output_model_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as handle:
        pickle.dump(bundle, handle)

    return {
        "status": "success",
        "model_path": str(output),
        "model_type": bundle["model_type"],
        "trained_semantic_tasks": semantic_report["trained_tasks"],
        "extraction_tasks": sorted(list(EXTRACTION_TASK_NAMES)),
        "metrics": bundle["metrics"],
        "gold_train_examples": semantic_report["gold_train_examples"],
        "gold_validation_examples": semantic_report["gold_validation_examples"],
        "weak_examples": semantic_report["weak_examples"],
    }


def load_model_bundle(model_path: str | Path) -> dict[str, Any]:
    with Path(model_path).open("rb") as handle:
        return pickle.load(handle)


def predict_rows(model_bundle: dict[str, Any], candidate_rows: list[dict], abstain_below: float = 0.45) -> list[dict]:
    semantic_component = model_bundle["semantic_component"]["bundle"]
    semantic_tasks: dict[str, OGMRATaskArtifact] = semantic_component["tasks"]
    outputs = []

    for row in candidate_rows:
        text = (row.get("input_text") or "").strip()
        normalized_payload: dict[str, Any] = {}
        labels: list[dict] = []
        task_outputs: list[dict[str, Any]] = []
        confidences: list[float] = []

        if text:
            for task_name, artifact in semantic_tasks.items():
                x = artifact.vectorizer.transform([text])
                if task_name in MULTILABEL_TASKS:
                    threshold = artifact.multilabel_threshold or 0.5
                    probabilities = artifact.estimator.predict_proba(x)[0]
                    selected = []
                    for idx, probability in enumerate(probabilities):
                        label = artifact.label_encoder.classes_[idx]
                        if float(probability) >= threshold:
                            selected.append(label)
                            labels.append(
                                {
                                    "task_name": task_name,
                                    "label_value": label,
                                    "label_confidence": float(probability),
                                    "rank": len(selected),
                                    "is_positive": True,
                                }
                            )
                            confidences.append(float(probability))
                    if selected:
                        normalized_payload[task_name] = selected
                        task_outputs.append(
                            {
                                "task_name": task_name,
                                "task_group": _task_group(task_name),
                                "component": "semantic_component",
                                "status": "predicted",
                                "value": selected,
                                "confidence": max(
                                    float(probability)
                                    for idx, probability in enumerate(probabilities)
                                    if artifact.label_encoder.classes_[idx] in selected
                                ),
                            }
                        )
                else:
                    label = artifact.estimator.predict(x)[0]
                    probabilities = artifact.estimator.predict_proba(x)[0]
                    classes = artifact.estimator.classes_
                    class_probability = 0.0
                    for idx, class_name in enumerate(classes):
                        if class_name == label:
                            class_probability = float(probabilities[idx])
                            break
                    normalized_payload[task_name] = label
                    labels.append(
                        {
                            "task_name": task_name,
                            "label_value": label,
                            "label_confidence": class_probability,
                            "rank": 1,
                            "is_positive": True,
                        }
                    )
                    confidences.append(class_probability)
                    task_outputs.append(
                        {
                            "task_name": task_name,
                            "task_group": _task_group(task_name),
                            "component": "semantic_component",
                            "status": "predicted",
                            "value": label,
                            "confidence": class_probability,
                        }
                    )

            extracted = extract_structured_fields(text)
            for task_name, value in extracted.items():
                if not value:
                    task_outputs.append(
                        {
                            "task_name": task_name,
                            "task_group": _task_group(task_name),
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
                        "task_group": _task_group(task_name),
                        "component": "extraction_component",
                        "status": "predicted",
                        "value": value,
                        "confidence": confidence,
                    }
                )

        normalized_payload = project_prediction_payload(normalized_payload)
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
                    "predictor": "heterogeneous_review_annotator_v1",
                    "semantic_component": {
                        "type": "ogmra_ws_semantic",
                        "trained_tasks": sorted(list(semantic_tasks.keys())),
                    },
                    "extraction_component": {
                        "type": "question_guided_extractor",
                        "task_names": sorted(list(EXTRACTION_TASK_NAMES)),
                    },
                    "task_outputs": task_outputs,
                },
                "normalized_payload": None if should_abstain else normalized_payload,
                "labels": [] if should_abstain else labels,
            }
        )
    return outputs


def predict_dataset(model_path: str | Path, candidates_path: str | Path, output_path: str | Path, abstain_below: float = 0.45) -> dict[str, Any]:
    model_bundle = load_model_bundle(model_path)
    candidates = load_jsonl(candidates_path)
    outputs = predict_rows(model_bundle, candidates, abstain_below=abstain_below)
    abstained = sum(1 for row in outputs if row["abstained"])
    write_jsonl(output_path, outputs)
    return {
        "status": "success",
        "model_path": str(model_path),
        "candidates_path": str(candidates_path),
        "output_path": str(output_path),
        "processed": len(outputs),
        "abstained": abstained,
    }
