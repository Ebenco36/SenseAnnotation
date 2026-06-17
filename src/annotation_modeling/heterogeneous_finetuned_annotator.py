from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from annotation_modeling.fine_tuned_semantic import load_model_bundle as load_semantic_bundle
from annotation_modeling.fine_tuned_semantic import predict_rows as predict_semantic_rows
from annotation_modeling.fine_tuned_semantic import train_finetuned_semantic
from annotation_modeling.hybrid_extractor import hybrid_extract_all
from annotation_modeling.io_utils import load_jsonl, write_jsonl
from annotation_modeling.schema import EXTRACTION_TASK_NAMES

# ── Post-processing constants ─────────────────────────────────────────────────

# Age groups that, when ALL present, collapse to the umbrella label
_AGE_GROUP_LABELS = {"children", "adolescents", "adults", "elderly"}
_UMBRELLA_AGE_LABEL = "all_age_groups"

# outcome is only valid when efficacy_effectiveness is in topic
_EFFICACY_LABEL = "efficacy_effectiveness"


# ── Post-processing rules ─────────────────────────────────────────────────────

def _apply_postprocessing(normalized_payload: dict) -> dict:
    """Apply VaxScope-style ontology consistency rules to predictions.

    Rules (in priority order):
    1. If 'efficacy_effectiveness' is NOT in revised_topic, clear revised_outcome
       (outcome fields are only meaningful for efficacy/effectiveness reviews).
    2. If all four core age groups are present in revised_population, replace them
       with the umbrella label 'all_age_groups'.
    """
    payload = dict(normalized_payload)

    # Rule 1: outcome requires efficacy context
    topic = payload.get("revised_topic") or []
    if isinstance(topic, list) and _EFFICACY_LABEL not in topic:
        if payload.get("revised_outcome"):
            payload["revised_outcome"] = []

    # Rule 2: collapse fine-grained age groups → all_age_groups
    population = payload.get("revised_population") or []
    if isinstance(population, list):
        pop_set = set(population)
        if _AGE_GROUP_LABELS.issubset(pop_set):
            # Replace the four specific labels with the umbrella
            pop_set -= _AGE_GROUP_LABELS
            pop_set.add(_UMBRELLA_AGE_LABEL)
            payload["revised_population"] = sorted(pop_set)

    return payload




def train_heterogeneous_finetuned_annotator(
    gold_dataset_path: str | Path,
    output_model_dir: str | Path,
    backbone: str = "microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext",
    weak_dataset_path: str | Path | None = None,
    holdout_fraction: float = 0.25,
    seed: int = 42,
    gold_repeats: int = 3,
    epochs: int = 2,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 2e-5,
    max_length: int = 384,
    max_steps: int | None = None,
    local_files_only: bool = True,
    tasks: list[str] | None = None,
    use_peft: bool = True,
    max_weak_to_gold_ratio: float | None = None,
    max_weak_examples_per_task: int | None = None,
    min_weak_task_confidence: float | None = None,
) -> dict[str, Any]:
    output_root = Path(output_model_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    semantic_dir = output_root / "semantic_component"
    semantic_report = train_finetuned_semantic(
        gold_dataset_path=gold_dataset_path,
        output_model_dir=semantic_dir,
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
        tasks=tasks,
        use_peft=use_peft,
        max_weak_to_gold_ratio=max_weak_to_gold_ratio,
        max_weak_examples_per_task=max_weak_examples_per_task,
        min_weak_task_confidence=min_weak_task_confidence,
    )
    semantic_bundle = load_semantic_bundle(semantic_dir)

    bundle = {
        "model_type": "heterogeneous_finetuned_annotator_v1",
        "semantic_component_dir": str(semantic_dir),
        "backbone": backbone,
        "use_peft": use_peft,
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
        "trained_semantic_tasks": semantic_report["trained_tasks"],
        "metrics": bundle["metrics"],
    }


def load_model_bundle(model_dir: str | Path) -> dict[str, Any]:
    root = Path(model_dir)
    with (root / "bundle.pkl").open("rb") as handle:
        bundle = pickle.load(handle)
    bundle["semantic_bundle"] = load_semantic_bundle(bundle["semantic_component_dir"])
    return bundle


def predict_rows(model_bundle: dict[str, Any], candidate_rows: list[dict], abstain_below: float = 0.45) -> list[dict]:
    semantic_predictions = predict_semantic_rows(model_bundle["semantic_bundle"], candidate_rows)
    outputs = []
    for semantic_prediction, row in zip(semantic_predictions, candidate_rows):
        text = (row.get("input_text") or "").strip()
        normalized_payload = dict(semantic_prediction.get("normalized_payload") or {})
        labels = list(semantic_prediction.get("labels") or [])
        confidences = [float(item.get("label_confidence", 0.0)) for item in labels]
        task_outputs = [
            {
                "task_name": item["task_name"],
                "task_group": "semantic_primary" if item["task_name"] != "other_diseases" else "semantic_auxiliary",
                "component": "semantic_component",
                "status": "predicted",
                "value": item["label_value"],
                "confidence": float(item["label_confidence"]),
            }
            for item in labels
        ]

        if text:
            extraction_results = hybrid_extract_all(text, use_qa=True)
            for task_name, result in extraction_results.items():
                if not result.value:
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
                confidence = result.confidence
                normalized_payload[task_name] = result.value
                labels.append(
                    {
                        "task_name": task_name,
                        "label_value": result.value,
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
                        "value": result.value,
                        "confidence": confidence,
                        "method": result.method,
                    }
                )

        # ── Ontology post-processing rules ────────────────────────────────────
        normalized_payload = _apply_postprocessing(normalized_payload)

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
                    "predictor": "heterogeneous_finetuned_annotator_v1",
                    "backbone": model_bundle["backbone"],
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
