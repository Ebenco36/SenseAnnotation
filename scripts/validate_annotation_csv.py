#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from annotation_modeling.annotation_validation import load_annotation_csv, normalize_annotation_row  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate and normalize an annotation CSV before it enters the gold set.")
    parser.add_argument("--annotations", required=True)
    parser.add_argument("--output-report", required=True)
    parser.add_argument("--output-normalized-csv")
    args = parser.parse_args()

    rows, missing_columns = load_annotation_csv(args.annotations)
    fatal_errors: list[dict] = []
    warnings: list[dict] = []
    normalized_rows: list[dict] = []
    doi_counts: Counter = Counter()

    if missing_columns:
        fatal_errors.append({"row": None, "errors": [f"missing_columns:{','.join(missing_columns)}"]})

    for index, row in enumerate(rows, start=2):
        normalized, row_errors, row_warnings = normalize_annotation_row(row)
        normalized_rows.append(normalized)
        doi = str(normalized.get("doi") or "").strip().lower()
        if doi:
            doi_counts[doi] += 1
        if row_errors:
            fatal_errors.append({"row": index, "doi": normalized.get("doi"), "errors": row_errors})
        if row_warnings:
            warnings.append({"row": index, "doi": normalized.get("doi"), "warnings": row_warnings})

    duplicate_dois = sorted([doi for doi, count in doi_counts.items() if count > 1])
    if duplicate_dois:
        fatal_errors.append({"row": None, "errors": [f"duplicate_dois:{','.join(duplicate_dois)}"]})

    report = {
        "status": "success" if not fatal_errors else "failed",
        "annotations": args.annotations,
        "row_count": len(rows),
        "fatal_error_count": len(fatal_errors),
        "warning_count": len(warnings),
        "fatal_errors": fatal_errors[:200],
        "warnings": warnings[:200],
        "duplicate_doi_count": len(duplicate_dois),
    }

    output_report = Path(args.output_report)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.output_normalized_csv:
        output_csv = Path(args.output_normalized_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(normalized_rows[0].keys()) if normalized_rows else []
        with output_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for row in normalized_rows:
                writer.writerow(row)

    print(json.dumps(report, indent=2))
    return 0 if not fatal_errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
