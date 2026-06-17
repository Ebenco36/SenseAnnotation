#!/usr/bin/env python3
import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.baseline_model import train_baseline  # noqa: E402
from annotation_modeling.fine_tuned_semantic import train_finetuned_semantic  # noqa: E402
from annotation_modeling.ogmra_ws_model import train_ogmra_ws  # noqa: E402
from annotation_modeling.schema import AUXILIARY_TASK_NAMES, PRIMARY_SEMANTIC_TASK_NAMES  # noqa: E402


DEFAULT_TASKS = sorted(PRIMARY_SEMANTIC_TASK_NAMES | AUXILIARY_TASK_NAMES)
METRIC_SPECS = {
    "disease": ["accuracy", "macro_f1"],
    "revised_population": ["micro_f1", "macro_f1"],
    "revised_topic": ["micro_f1", "macro_f1"],
    "revised_outcome": ["micro_f1", "macro_f1"],
    "revised_study_type": ["micro_f1", "macro_f1"],
    "revised_review_type": ["micro_f1", "macro_f1"],
    "other_diseases": ["micro_f1", "macro_f1"],
}
MODEL_KEYS = ("baseline", "ogmra_ws", "fine_tuned_semantic")


def _collect_metric(reports: list[dict], task_name: str, metric_name: str) -> list[float]:
    values: list[float] = []
    for report in reports:
        task_metrics = report["metrics"].get(task_name) or {}
        value = task_metrics.get(metric_name)
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _summarize(values: list[float]) -> dict | None:
    if not values:
        return None
    return {
        "n": len(values),
        "mean": statistics.fmean(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
    }


def _mean_or_none(summary: dict | None) -> float | None:
    if not summary:
        return None
    return summary["mean"]


def _delta(left: dict | None, right: dict | None) -> float | None:
    left_mean = _mean_or_none(left)
    right_mean = _mean_or_none(right)
    if left_mean is None or right_mean is None:
        return None
    return left_mean - right_mean


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run repeated-split semantic evaluation for the baseline, OGMRA-WS, and fine-tuned semantic model."
    )
    parser.add_argument("--gold-dataset", required=True)
    parser.add_argument("--weak-dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--gold-repeats", type=int, default=5)
    parser.add_argument("--seed-start", type=int, default=42)
    parser.add_argument("--backbone", default="microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract-fulltext")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-steps", type=int, default=1)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-weak-to-gold-ratio", type=float, default=None)
    parser.add_argument("--max-weak-examples-per-task", type=int, default=None)
    parser.add_argument("--min-weak-task-confidence", type=float, default=None)
    parser.add_argument("--tasks", nargs="+", default=DEFAULT_TASKS)
    args = parser.parse_args()

    selected_tasks = [task for task in args.tasks if task in METRIC_SPECS]
    if not selected_tasks:
        raise ValueError("No valid semantic tasks were selected for evaluation.")

    reports_by_model = {model_key: [] for model_key in MODEL_KEYS}

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)
        for offset in range(args.repeats):
            seed = args.seed_start + offset
            baseline_path = tmpdir / f"baseline_{seed}.pkl"
            ogmra_path = tmpdir / f"ogmra_{seed}.pkl"
            fine_dir = tmpdir / f"fine_tuned_{seed}"

            reports_by_model["baseline"].append(
                train_baseline(
                    dataset_path=args.gold_dataset,
                    output_model_path=baseline_path,
                    holdout_fraction=args.holdout_fraction,
                    seed=seed,
                )
            )
            reports_by_model["ogmra_ws"].append(
                train_ogmra_ws(
                    gold_dataset_path=args.gold_dataset,
                    weak_dataset_path=args.weak_dataset,
                    output_model_path=ogmra_path,
                    holdout_fraction=args.holdout_fraction,
                    seed=seed,
                    gold_repeats=args.gold_repeats,
                )
            )
            reports_by_model["fine_tuned_semantic"].append(
                train_finetuned_semantic(
                    gold_dataset_path=args.gold_dataset,
                    weak_dataset_path=args.weak_dataset,
                    output_model_dir=fine_dir,
                    backbone=args.backbone,
                    holdout_fraction=args.holdout_fraction,
                    seed=seed,
                    gold_repeats=args.gold_repeats,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    max_length=args.max_length,
                    max_steps=args.max_steps,
                    local_files_only=args.local_files_only,
                    tasks=selected_tasks,
                    max_weak_to_gold_ratio=args.max_weak_to_gold_ratio,
                    max_weak_examples_per_task=args.max_weak_examples_per_task,
                    min_weak_task_confidence=args.min_weak_task_confidence,
                )
            )

    comparison: dict[str, dict] = {}
    for task_name in selected_tasks:
        comparison[task_name] = {}
        for metric_name in METRIC_SPECS[task_name]:
            summaries = {
                model_key: _summarize(_collect_metric(reports_by_model[model_key], task_name, metric_name))
                for model_key in MODEL_KEYS
            }
            comparison[task_name][metric_name] = {
                **summaries,
                "deltas": {
                    "fine_tuned_minus_ogmra_ws": _delta(summaries["fine_tuned_semantic"], summaries["ogmra_ws"]),
                    "fine_tuned_minus_baseline": _delta(summaries["fine_tuned_semantic"], summaries["baseline"]),
                    "ogmra_ws_minus_baseline": _delta(summaries["ogmra_ws"], summaries["baseline"]),
                },
            }

    report = {
        "status": "success",
        "gold_dataset": args.gold_dataset,
        "weak_dataset": args.weak_dataset,
        "repeats": args.repeats,
        "holdout_fraction": args.holdout_fraction,
        "gold_repeats": args.gold_repeats,
        "tasks": selected_tasks,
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
