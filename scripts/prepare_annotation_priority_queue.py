#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.io_utils import ensure_serializable_label_list, load_jsonl  # noqa: E402
from annotation_modeling.ontology import normalize_task_label  # noqa: E402


TARGET_TASKS = ("revised_population", "revised_topic", "revised_study_type")
TASK_PRIORITY = {
    "revised_population": 1.0,
    "revised_topic": 1.0,
    "revised_study_type": 1.1,
}


def _normalize_multilabel(value: Any, task_name: str) -> list[str]:
    return ensure_serializable_label_list(normalize_task_label(task_name, value) or [])


def _load_gold_label_counts(gold_dataset_path: str | Path) -> dict[str, Counter]:
    rows = load_jsonl(gold_dataset_path)
    counters = {task_name: Counter() for task_name in TARGET_TASKS}
    for row in rows:
        labels = row.get("labels") or {}
        for task_name in TARGET_TASKS:
            for label in _normalize_multilabel(labels.get(task_name), task_name):
                counters[task_name][label] += 1
    return counters


def _load_prediction_map(path: str | Path | None) -> dict[str, dict] | None:
    if not path:
        return None
    rows = load_jsonl(path)
    result = {}
    for row in rows:
        doi = str(row.get("doi") or "").strip().lower()
        primary_id = str(row.get("primary_id") or "").strip()
        key = doi or primary_id
        if key:
            result[key] = row
    return result


def _prediction_labels(prediction_row: dict | None, task_name: str) -> list[str]:
    if not prediction_row:
        return []
    payload = prediction_row.get("normalized_payload") or {}
    return _normalize_multilabel(payload.get(task_name), task_name)


def _rarity_weight(count: int) -> float:
    return 1.0 / math.sqrt(max(count, 1))


def _uncertainty_bonus(confidence: float) -> float:
    if confidence <= 0.0:
        return 0.25
    if 0.45 <= confidence <= 0.8:
        return 0.5
    return 0.1


def _coverage_gap_bonus(task_name: str, labels: list[str], gold_counts: dict[str, Counter]) -> float:
    if not labels:
        return 0.0
    return sum(_rarity_weight(gold_counts[task_name][label]) for label in labels)


def _disagreement_bonus(
    task_name: str,
    weak_labels: list[str],
    ogmra_prediction: dict | None,
    alternate_prediction: dict | None,
) -> tuple[float, list[str]]:
    if not ogmra_prediction or not alternate_prediction:
        return 0.0, []
    ogmra_labels = set(_prediction_labels(ogmra_prediction, task_name))
    alternate_labels = set(_prediction_labels(alternate_prediction, task_name))
    if ogmra_labels == alternate_labels == set(weak_labels):
        return 0.0, []
    notes = []
    bonus = 0.0
    if ogmra_labels != alternate_labels:
        bonus += 0.75
        notes.append(f"model_disagreement:{sorted(ogmra_labels)}!={sorted(alternate_labels)}")
    weak_set = set(weak_labels)
    if weak_set and weak_set != ogmra_labels:
        bonus += 0.35
        notes.append(f"weak_vs_ogmra:{sorted(weak_set)}!={sorted(ogmra_labels)}")
    if weak_set and weak_set != alternate_labels:
        bonus += 0.35
        notes.append(f"weak_vs_alt:{sorted(weak_set)}!={sorted(alternate_labels)}")
    return bonus, notes


def build_priority_queue(
    *,
    gold_dataset_path: str | Path,
    weak_dataset_path: str | Path,
    output_json: str | Path,
    output_csv: str | Path | None = None,
    ogmra_predictions_path: str | Path | None = None,
    alternate_predictions_path: str | Path | None = None,
    limit: int = 250,
) -> dict[str, Any]:
    gold_counts = _load_gold_label_counts(gold_dataset_path)
    weak_rows = load_jsonl(weak_dataset_path)
    ogmra_map = _load_prediction_map(ogmra_predictions_path)
    alternate_map = _load_prediction_map(alternate_predictions_path)

    ranked = []
    for row in weak_rows:
        if not row.get("has_weak_signal"):
            continue
        candidate_score = 0.0
        task_reasons: list[dict[str, Any]] = []
        task_focus: list[str] = []
        weak_labels_by_task = row.get("weak_labels") or {}
        confidences = row.get("weak_task_confidences") or {}
        key = str(row.get("doi") or "").strip().lower() or str(row.get("primary_id") or "").strip()
        ogmra_prediction = ogmra_map.get(key) if ogmra_map else None
        alternate_prediction = alternate_map.get(key) if alternate_map else None

        for task_name in TARGET_TASKS:
            labels = _normalize_multilabel(weak_labels_by_task.get(task_name), task_name)
            confidence = float(confidences.get(task_name) or 0.0)
            if not labels and confidence == 0.0:
                continue

            rarity = _coverage_gap_bonus(task_name, labels, gold_counts)
            uncertainty = _uncertainty_bonus(confidence)
            disagreement, disagreement_notes = _disagreement_bonus(
                task_name,
                labels,
                ogmra_prediction,
                alternate_prediction,
            )
            task_score = TASK_PRIORITY[task_name] * (rarity + uncertainty + disagreement)
            candidate_score += task_score
            task_focus.append(task_name)
            task_reasons.append(
                {
                    "task_name": task_name,
                    "weak_labels": labels,
                    "weak_confidence": confidence,
                    "rarity_score": rarity,
                    "uncertainty_bonus": uncertainty,
                    "disagreement_bonus": disagreement,
                    "notes": disagreement_notes,
                    "task_score": task_score,
                }
            )

        if not task_reasons:
            continue

        ranked.append(
            {
                "primary_id": row.get("primary_id"),
                "doi": row.get("doi"),
                "title": row.get("title"),
                "journal": row.get("journal"),
                "year": row.get("year"),
                "source": row.get("source"),
                "priority_score": round(candidate_score, 6),
                "task_focus": sorted(set(task_focus)),
                "task_reasons": task_reasons,
                "input_text": row.get("input_text"),
            }
        )

    ranked.sort(key=lambda item: item["priority_score"], reverse=True)
    top_ranked = ranked[:limit]
    report = {
        "status": "success",
        "gold_dataset": str(gold_dataset_path),
        "weak_dataset": str(weak_dataset_path),
        "target_tasks": list(TARGET_TASKS),
        "limit": limit,
        "candidate_count": len(ranked),
        "selected_count": len(top_ranked),
        "used_ogmra_predictions": bool(ogmra_predictions_path),
        "used_alternate_predictions": bool(alternate_predictions_path),
        "gold_label_counts": {task_name: dict(counter) for task_name, counter in gold_counts.items()},
        "candidates": top_ranked,
    }

    output_json_path = Path(output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if output_csv:
        output_csv_path = Path(output_csv)
        output_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with output_csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "rank",
                    "primary_id",
                    "doi",
                    "title",
                    "journal",
                    "year",
                    "source",
                    "priority_score",
                    "task_focus",
                    "task_summary",
                ],
            )
            writer.writeheader()
            for idx, candidate in enumerate(top_ranked, start=1):
                writer.writerow(
                    {
                        "rank": idx,
                        "primary_id": candidate.get("primary_id"),
                        "doi": candidate.get("doi"),
                        "title": candidate.get("title"),
                        "journal": candidate.get("journal"),
                        "year": candidate.get("year"),
                        "source": candidate.get("source"),
                        "priority_score": candidate.get("priority_score"),
                        "task_focus": "|".join(candidate.get("task_focus") or []),
                        "task_summary": " || ".join(
                            f"{item['task_name']}:{','.join(item['weak_labels']) or '-'}"
                            for item in candidate.get("task_reasons") or []
                        ),
                    }
                )

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a priority queue for gold annotation expansion.")
    parser.add_argument("--gold-dataset", required=True)
    parser.add_argument("--weak-dataset", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv")
    parser.add_argument("--ogmra-predictions")
    parser.add_argument("--alternate-predictions")
    parser.add_argument("--limit", type=int, default=250)
    args = parser.parse_args()

    report = build_priority_queue(
        gold_dataset_path=args.gold_dataset,
        weak_dataset_path=args.weak_dataset,
        output_json=args.output_json,
        output_csv=args.output_csv,
        ogmra_predictions_path=args.ogmra_predictions,
        alternate_predictions_path=args.alternate_predictions,
        limit=args.limit,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
