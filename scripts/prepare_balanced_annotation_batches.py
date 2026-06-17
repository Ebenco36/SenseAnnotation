#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


TARGET_TASKS = ("revised_population", "revised_topic", "revised_study_type")


def _load_queue(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _task_reasons_map(candidate: dict[str, Any]) -> dict[str, dict[str, Any]]:
    result = {}
    for reason in candidate.get("task_reasons") or []:
        task_name = str(reason.get("task_name") or "").strip()
        if task_name:
            result[task_name] = reason
    return result


def _label_weight(gold_count: int) -> float:
    return 1.0 / math.sqrt(max(gold_count, 1))


def _score_candidate(
    candidate: dict[str, Any],
    *,
    gold_counts: dict[str, dict[str, int]],
    selected_task_counts: Counter,
    selected_label_counts: dict[str, Counter],
    selected_keys: set[str],
) -> tuple[float, list[str]]:
    candidate_key = str(candidate.get("doi") or "").strip().lower() or str(candidate.get("primary_id") or "").strip()
    if not candidate_key or candidate_key in selected_keys:
        return float("-inf"), []

    reasons = _task_reasons_map(candidate)
    score = 0.15 * float(candidate.get("priority_score") or 0.0)
    notes: list[str] = []

    for task_name in TARGET_TASKS:
        task_reason = reasons.get(task_name)
        if not task_reason:
            continue

        weak_labels = [str(label).strip() for label in (task_reason.get("weak_labels") or []) if str(label).strip()]
        if not weak_labels:
            continue

        task_balance = 1.0 / (1.0 + selected_task_counts[task_name])
        score += 0.75 * task_balance
        notes.append(f"{task_name}:task_balance={task_balance:.3f}")

        for label in weak_labels:
            gold_count = int((gold_counts.get(task_name) or {}).get(label, 0))
            rarity = _label_weight(gold_count)
            already_selected = int(selected_label_counts[task_name][label])
            novelty = 1.0 / (1.0 + already_selected)
            label_score = rarity * novelty
            score += label_score
            notes.append(
                f"{task_name}:{label}:gold={gold_count}:selected={already_selected}:label_score={label_score:.3f}"
            )

    return score, notes


def build_balanced_batches(
    *,
    queue_path: str | Path,
    output_json: str | Path,
    output_csv_prefix: str | Path,
    batch_size: int = 50,
    batch_count: int = 3,
) -> dict[str, Any]:
    queue = _load_queue(queue_path)
    candidates = list(queue.get("candidates") or [])
    gold_counts = queue.get("gold_label_counts") or {}

    selected_task_counts: Counter = Counter()
    selected_label_counts: dict[str, Counter] = {task_name: Counter() for task_name in TARGET_TASKS}
    selected_keys: set[str] = set()
    ranked_batches: list[list[dict[str, Any]]] = []

    for _batch_index in range(batch_count):
        batch_rows: list[dict[str, Any]] = []
        while len(batch_rows) < batch_size:
            best_candidate: dict[str, Any] | None = None
            best_score = float("-inf")
            best_notes: list[str] = []

            for candidate in candidates:
                score, notes = _score_candidate(
                    candidate,
                    gold_counts=gold_counts,
                    selected_task_counts=selected_task_counts,
                    selected_label_counts=selected_label_counts,
                    selected_keys=selected_keys,
                )
                if score > best_score:
                    best_score = score
                    best_candidate = candidate
                    best_notes = notes

            if not best_candidate or best_score == float("-inf"):
                break

            candidate_key = str(best_candidate.get("doi") or "").strip().lower() or str(best_candidate.get("primary_id") or "").strip()
            selected_keys.add(candidate_key)
            enriched = dict(best_candidate)
            enriched["balanced_selection_score"] = round(best_score, 6)
            enriched["balanced_selection_notes"] = best_notes
            batch_rows.append(enriched)

            for reason in enriched.get("task_reasons") or []:
                task_name = str(reason.get("task_name") or "").strip()
                if task_name not in TARGET_TASKS:
                    continue
                weak_labels = [str(label).strip() for label in (reason.get("weak_labels") or []) if str(label).strip()]
                if not weak_labels:
                    continue
                selected_task_counts[task_name] += 1
                for label in weak_labels:
                    selected_label_counts[task_name][label] += 1

        ranked_batches.append(batch_rows)

    report = {
        "status": "success",
        "queue_path": str(queue_path),
        "batch_size": batch_size,
        "batch_count": batch_count,
        "selected_total": sum(len(batch) for batch in ranked_batches),
        "task_coverage": {task_name: selected_task_counts[task_name] for task_name in TARGET_TASKS},
        "label_coverage": {task_name: dict(counter) for task_name, counter in selected_label_counts.items()},
        "batches": ranked_batches,
    }

    output_json_path = Path(output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    csv_prefix = Path(output_csv_prefix)
    csv_prefix.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "batch",
        "rank_in_batch",
        "primary_id",
        "doi",
        "title",
        "journal",
        "year",
        "source",
        "priority_score",
        "balanced_selection_score",
        "task_focus",
        "task_summary",
    ]
    all_rows: list[dict[str, Any]] = []
    for batch_index, batch_rows in enumerate(ranked_batches, start=1):
        batch_path = csv_prefix.parent / f"{csv_prefix.name}_batch_{batch_index:02d}.csv"
        with batch_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for rank, candidate in enumerate(batch_rows, start=1):
                output_row = {
                    "batch": batch_index,
                    "rank_in_batch": rank,
                    "primary_id": candidate.get("primary_id"),
                    "doi": candidate.get("doi"),
                    "title": candidate.get("title"),
                    "journal": candidate.get("journal"),
                    "year": candidate.get("year"),
                    "source": candidate.get("source"),
                    "priority_score": candidate.get("priority_score"),
                    "balanced_selection_score": candidate.get("balanced_selection_score"),
                    "task_focus": "|".join(candidate.get("task_focus") or []),
                    "task_summary": " || ".join(
                        f"{item['task_name']}:{','.join(item.get('weak_labels') or []) or '-'}"
                        for item in (candidate.get("task_reasons") or [])
                    ),
                }
                writer.writerow(output_row)
                all_rows.append(output_row)

    all_path = csv_prefix.parent / f"{csv_prefix.name}_all.csv"
    with all_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in all_rows:
            writer.writerow(row)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare balanced annotation batches from a ranked priority queue.")
    parser.add_argument("--queue", required=True, help="Priority queue JSON from prepare_annotation_priority_queue.py")
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--output-csv-prefix", required=True)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--batch-count", type=int, default=3)
    args = parser.parse_args()

    report = build_balanced_batches(
        queue_path=args.queue,
        output_json=args.output_json,
        output_csv_prefix=args.output_csv_prefix,
        batch_size=args.batch_size,
        batch_count=args.batch_count,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
