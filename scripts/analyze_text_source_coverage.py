#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.annotation_validation import load_annotation_csv, normalize_annotation_row  # noqa: E402
from annotation_modeling.text_source_analysis import analyze_text_source_coverage, load_text_index  # noqa: E402


LEGACY_TO_REVISED = {
    "population": "revised_population",
    "outcome": "revised_outcome",
    "topic": "revised_topic",
    "study_type": "revised_study_type",
    "review_type": "revised_review_type",
}


def _upgrade_legacy_row(row: dict[str, str]) -> dict[str, str]:
    upgraded = dict(row)
    for legacy_key, revised_key in LEGACY_TO_REVISED.items():
        if revised_key not in upgraded or not str(upgraded.get(revised_key) or "").strip():
            upgraded[revised_key] = str(upgraded.get(legacy_key) or "").strip()
    return upgraded


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze whether annotation targets are supported by abstract-only text or require document-backed text.")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--texts", required=True)
    parser.add_argument("--output-report", required=True)
    parser.add_argument("--output-rows-csv")
    args = parser.parse_args()

    rows, missing_columns = load_annotation_csv(args.annotations)
    tolerable_missing = sorted([column for column in missing_columns if column in LEGACY_TO_REVISED.values()])
    blocking_missing = sorted([column for column in missing_columns if column not in LEGACY_TO_REVISED.values()])
    if blocking_missing:
        raise ValueError(f"Annotation CSV is missing required columns: {', '.join(blocking_missing)}")
    if missing_columns and not tolerable_missing:
        raise ValueError(f"Annotation CSV is missing required columns: {', '.join(missing_columns)}")

    normalized_rows = []
    for row in rows:
        normalized, row_errors, _row_warnings = normalize_annotation_row(_upgrade_legacy_row(row))
        if row_errors:
            continue
        normalized_rows.append(normalized)

    report = analyze_text_source_coverage(normalized_rows, load_text_index(args.texts))

    output_report = Path(args.output_report)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.output_rows_csv:
        csv_path = Path(args.output_rows_csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = ["example_id", "doi", "text_source", "has_resolved_text", "abstract_char_count", "hybrid_input_char_count"]
        task_names = sorted(report["task_summary"].keys())
        for task_name in task_names:
            fieldnames.append(f"{task_name}_support_status")
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in report["row_diagnostics"]:
                output_row = {key: row.get(key) for key in fieldnames if key in row}
                for task_name in task_names:
                    output_row[f"{task_name}_support_status"] = (row.get("task_results") or {}).get(task_name, {}).get("support_status")
                writer.writerow(output_row)

    compact_report = {key: value for key, value in report.items() if key != "row_diagnostics"}
    compact_report["row_diagnostics_count"] = len(report.get("row_diagnostics") or [])
    print(json.dumps(compact_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
