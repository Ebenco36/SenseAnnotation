#!/usr/bin/env python3
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.io_utils import load_jsonl  # noqa: E402
from annotation_modeling.weak_supervision import infer_weak_labels  # noqa: E402


TASKS = [
    "disease",
    "revised_population",
    "revised_topic",
    "revised_outcome",
    "revised_study_type",
    "revised_review_type",
    "other_diseases",
]


def _as_set(value):
    if isinstance(value, list):
        return {str(item).strip() for item in value if str(item).strip()}
    if value:
        return {str(value).strip()}
    return set()


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit weak-supervision quality against the gold annotation set.")
    parser.add_argument("--gold-dataset", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    rows = load_jsonl(args.gold_dataset)
    by_task = {}
    examples = {}

    for task in TASKS:
        tp = fp = fn = 0
        weak_label_counter = Counter()
        gold_label_counter = Counter()
        false_positive_counter = Counter()
        false_negative_counter = Counter()
        confidence_values = []
        example_rows = []

        for row in rows:
            labels = row.get("labels") or {}
            weak = infer_weak_labels(row.get("input_text") or "")
            gold_set = _as_set(labels.get(task))
            weak_set = _as_set(weak.labels.get(task))

            gold_label_counter.update(gold_set)
            weak_label_counter.update(weak_set)
            false_positive_counter.update(weak_set - gold_set)
            false_negative_counter.update(gold_set - weak_set)
            tp += len(gold_set & weak_set)
            fp += len(weak_set - gold_set)
            fn += len(gold_set - weak_set)

            if weak_set:
                confidence_values.append(float((weak.task_confidences or {}).get(task) or 0.0))

            if weak_set != gold_set and len(example_rows) < 8:
                example_rows.append(
                    {
                        "example_id": row.get("example_id"),
                        "doi": row.get("doi"),
                        "task": task,
                        "gold": sorted(gold_set),
                        "weak": sorted(weak_set),
                        "weak_confidence": float((weak.task_confidences or {}).get(task) or 0.0),
                    }
                )

        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        by_task[task] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": precision,
            "recall": recall,
            "mean_weak_confidence": (sum(confidence_values) / len(confidence_values)) if confidence_values else 0.0,
            "gold_label_counts": dict(gold_label_counter.most_common()),
            "weak_label_counts": dict(weak_label_counter.most_common()),
            "false_positive_labels": dict(false_positive_counter.most_common()),
            "false_negative_labels": dict(false_negative_counter.most_common()),
        }
        examples[task] = example_rows

    report = {
        "status": "success",
        "gold_dataset": args.gold_dataset,
        "by_task": by_task,
        "example_mismatches": examples,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
