#!/usr/bin/env python3
import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.io_utils import ensure_serializable_label_list, load_jsonl  # noqa: E402
from annotation_modeling.ontology import normalize_task_label  # noqa: E402
from annotation_modeling.ogmra_ws_model import load_model_bundle as load_ogmra_bundle  # noqa: E402
from annotation_modeling.ogmra_ws_model import predict_rows as predict_ogmra_rows  # noqa: E402
from annotation_modeling.ogmra_ws_model import train_ogmra_ws  # noqa: E402
from annotation_modeling.schema import PRIMARY_SEMANTIC_TASK_NAMES  # noqa: E402
from annotation_modeling.selective_hybrid_semantic import (  # noqa: E402
    load_model_bundle as load_hybrid_bundle,
)
from annotation_modeling.selective_hybrid_semantic import predict_rows as predict_hybrid_rows  # noqa: E402
from annotation_modeling.selective_hybrid_semantic import train_selective_hybrid_semantic  # noqa: E402


TASK_METRICS = {
    "disease": ["accuracy", "macro_f1"],
    "revised_population": ["micro_f1", "macro_f1"],
    "revised_topic": ["micro_f1", "macro_f1"],
    "revised_outcome": ["micro_f1", "macro_f1"],
    "revised_study_type": ["micro_f1", "macro_f1"],
    "revised_review_type": ["micro_f1", "macro_f1"],
}
MODEL_KEYS = ("ogmra_ws", "selective_hybrid")


def _load_gold_rows(dataset_path: str | Path) -> list[dict]:
    rows = load_jsonl(dataset_path)
    outputs = []
    for idx, row in enumerate(rows, start=1):
        text = (row.get("input_text") or "").strip()
        if not text:
            continue
        labels = {}
        for task_name in PRIMARY_SEMANTIC_TASK_NAMES:
            labels[task_name] = normalize_task_label(task_name, (row.get("labels") or {}).get(task_name))
        outputs.append({**row, "primary_id": row.get("primary_id", idx), "labels": labels})
    return outputs


def _prediction_payload_to_labels(prediction: dict[str, Any], task_name: str):  # type: ignore[name-defined]
    payload = prediction.get("normalized_payload") or {}
    if task_name == "disease":
        value = payload.get(task_name)
        return None if value is None else str(value)
    return ensure_serializable_label_list(payload.get(task_name) or [])


def _score_task(task_name: str, gold_rows: list[dict], predictions: list[dict]) -> dict[str, float] | None:
    if task_name == "disease":
        gold = []
        pred = []
        for row, prediction in zip(gold_rows, predictions):
            gold_value = (row.get("labels") or {}).get(task_name)
            if not gold_value:
                continue
            gold.append(gold_value)
            predicted_value = _prediction_payload_to_labels(prediction, task_name)
            pred.append(predicted_value if predicted_value is not None else "__missing__")
        if len(gold) < 2:
            return None
        return {
            "accuracy": float(accuracy_score(gold, pred)),
            "macro_f1": float(f1_score(gold, pred, average="macro", zero_division=0)),
        }

    label_space = sorted(
        {
            label
            for row in gold_rows
            for label in ensure_serializable_label_list(((row.get("labels") or {}).get(task_name) or []))
        }
    )
    if not label_space:
        return None
    gold_matrix = []
    pred_matrix = []
    example_count = 0
    for row, prediction in zip(gold_rows, predictions):
        gold_labels = ensure_serializable_label_list(((row.get("labels") or {}).get(task_name) or []))
        if not gold_labels:
            continue
        pred_labels = ensure_serializable_label_list(_prediction_payload_to_labels(prediction, task_name) or [])
        gold_matrix.append([1 if label in gold_labels else 0 for label in label_space])
        pred_matrix.append([1 if label in pred_labels else 0 for label in label_space])
        example_count += 1
    if example_count < 2:
        return None
    return {
        "micro_f1": float(f1_score(gold_matrix, pred_matrix, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(gold_matrix, pred_matrix, average="macro", zero_division=0)),
    }


def _summarize(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _collect_task_metric(reports: dict[str, list[dict]], model_key: str, task_name: str, metric_name: str) -> list[float]:
    values = []
    for report in reports[model_key]:
        task_metrics = report.get(task_name) or {}
        value = task_metrics.get(metric_name)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate selective hybrid semantic routing against OGMRA-WS.")
    parser.add_argument("--gold-dataset", required=True)
    parser.add_argument("--weak-dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--routed-tasks", nargs="+", default=["revised_outcome"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--gold-repeats", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=10)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-weak-to-gold-ratio", type=float, default=None)
    parser.add_argument("--max-weak-examples-per-task", type=int, default=None)
    parser.add_argument("--min-weak-task-confidence", type=float, default=None)
    args = parser.parse_args()

    gold_rows = _load_gold_rows(args.gold_dataset)
    reports = {key: [] for key in MODEL_KEYS}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)
        for offset in range(args.repeats):
            seed = args.seed_start + offset
            _, validation_rows = train_test_split(
                gold_rows,
                test_size=args.holdout_fraction,
                random_state=seed,
            )

            ogmra_model_path = tmpdir_path / f"ogmra_{seed}.pkl"
            train_ogmra_ws(
                gold_dataset_path=args.gold_dataset,
                weak_dataset_path=args.weak_dataset,
                output_model_path=ogmra_model_path,
                holdout_fraction=args.holdout_fraction,
                seed=seed,
                gold_repeats=args.gold_repeats,
            )
            ogmra_bundle = load_ogmra_bundle(ogmra_model_path)
            ogmra_predictions = predict_ogmra_rows(ogmra_bundle, validation_rows, abstain_below=0.0)

            hybrid_model_dir = tmpdir_path / f"hybrid_{seed}"
            train_selective_hybrid_semantic(
                gold_dataset_path=args.gold_dataset,
                weak_dataset_path=args.weak_dataset,
                output_model_dir=hybrid_model_dir,
                routed_tasks=args.routed_tasks,
                holdout_fraction=args.holdout_fraction,
                seed=seed,
                gold_repeats=args.gold_repeats,
                backbone=args.backbone,
                epochs=args.epochs,
                batch_size=args.batch_size,
                learning_rate=args.learning_rate,
                max_length=args.max_length,
                max_steps=args.max_steps,
                local_files_only=args.local_files_only,
                max_weak_to_gold_ratio=args.max_weak_to_gold_ratio,
                max_weak_examples_per_task=args.max_weak_examples_per_task,
                min_weak_task_confidence=args.min_weak_task_confidence,
            )
            hybrid_bundle = load_hybrid_bundle(hybrid_model_dir)
            hybrid_predictions = predict_hybrid_rows(hybrid_bundle, validation_rows, abstain_below=0.0)

            reports["ogmra_ws"].append(
                {task_name: _score_task(task_name, validation_rows, ogmra_predictions) for task_name in TASK_METRICS}
            )
            reports["selective_hybrid"].append(
                {task_name: _score_task(task_name, validation_rows, hybrid_predictions) for task_name in TASK_METRICS}
            )

    comparison = {}
    for task_name, metric_names in TASK_METRICS.items():
        comparison[task_name] = {}
        for metric_name in metric_names:
            ogmra_values = _collect_task_metric(reports, "ogmra_ws", task_name, metric_name)
            hybrid_values = _collect_task_metric(reports, "selective_hybrid", task_name, metric_name)
            ogmra_summary = _summarize(ogmra_values)
            hybrid_summary = _summarize(hybrid_values)
            comparison[task_name][metric_name] = {
                "ogmra_ws": ogmra_summary,
                "selective_hybrid": hybrid_summary,
                "delta_hybrid_minus_ogmra": None
                if not ogmra_summary or not hybrid_summary
                else hybrid_summary["mean"] - ogmra_summary["mean"],
            }

    report = {
        "status": "success",
        "gold_dataset": args.gold_dataset,
        "weak_dataset": args.weak_dataset,
        "routed_tasks": args.routed_tasks,
        "repeats": args.repeats,
        "holdout_fraction": args.holdout_fraction,
        "gold_repeats": args.gold_repeats,
        "fine_tuned_config": {
            "backbone": args.backbone,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "max_length": args.max_length,
            "max_steps": args.max_steps,
            "local_files_only": args.local_files_only,
            "max_weak_to_gold_ratio": args.max_weak_to_gold_ratio,
            "max_weak_examples_per_task": args.max_weak_examples_per_task,
            "min_weak_task_confidence": args.min_weak_task_confidence,
        },
        "comparison": comparison,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
